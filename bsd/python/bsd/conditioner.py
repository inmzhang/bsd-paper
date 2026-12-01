"""High-level BSD two-sector cavity conditioner wrapping Rust `CavityEngine`."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np
import stim

from ._bsd import BetheJointScorer, CavityEngine, ReciprocalEngine
from .dem import SectorGraph, build_sector_graph, row_mask, xor_prob


@dataclass(slots=True)
class ConditionedShot:
    s_z: np.ndarray | None
    dirty_indices: np.ndarray
    p_dyn_dirty: np.ndarray
    reachable: bool
    condition_ns: int


class BSDConditioner:
    """Zero-fallback two-sector approximate Schur-complement conditioner (`SP10` / `PriorExport`)."""

    def __init__(
        self,
        circuit: stim.Circuit | None,
        full_dem: stim.DetectorErrorModel | None = None,
        *,
        matrices=None,
        sector_map: tuple[Iterable[int], Iterable[int], Iterable[int]] | None = None,
        beta_cal: float = 1.0,
        damping: float = 0.5,
        iterations: int = 10,
        zero_iterations: int = 10,
        dirty_tol: float = 0.05,
        two_pass: bool = False,
        reciprocal: bool = False,
        recip_z_iters: int = 10,
        recip_x_iters: int = 10,
        recip_gate_llr: float = 0.0,
    ):
        reciprocal = bool(two_pass or reciprocal)
        if not (0.0 < beta_cal <= 1.0):
            raise ValueError("beta_cal must lie in (0, 1]")
        self.beta_cal = float(beta_cal)
        self.damping = float(damping)
        self.iterations = int(iterations)
        self.zero_iterations = int(zero_iterations)
        self.dirty_tol = float(dirty_tol)

        self.graph: SectorGraph = build_sector_graph(
            circuit, full_dem, matrices=matrices, sector_map=sector_map
        )
        g = self.graph
        self.bypass = g.bypass
        self._empty_i32 = np.empty(0, dtype=np.int32)
        self._empty_f64 = np.empty(0, dtype=np.float64)

        if not self.bypass:
            self._engine: CavityEngine | None = CavityEngine(
                len(g.opposite),
                len(g.fps),
                len(g.z_labels),
                np.ascontiguousarray(g.x_check.indptr, dtype=np.int32),
                np.ascontiguousarray(g.x_check.indices, dtype=np.int32),
                np.ascontiguousarray(g.x_weights, dtype=np.float64),
                np.ascontiguousarray(g.p_pure, dtype=np.float64),
                np.ascontiguousarray(g.p_base_z, dtype=np.float64),
                np.ascontiguousarray(g.bridge_fp, dtype=np.int32),
                np.ascontiguousarray(g.bridge_z, dtype=np.int32),
                np.ascontiguousarray(g.bridge_p, dtype=np.float64),
                np.ascontiguousarray(g.bridge_ptr, dtype=np.int32),
                np.ascontiguousarray(g.bridge_by_z, dtype=np.int32),
                self.beta_cal,
                self.damping,
                self.iterations,
                self.zero_iterations,
                self.dirty_tol,
            )
            self._quiet = np.asarray(self._engine.quiet, dtype=np.float64)
            self._quiet_weights = np.asarray(self._engine.quiet_weights, dtype=np.float64)
            # Bind the native Rust fast path directly onto the instance to eliminate
            # per-shot Python wrapper & `s_x.flags` overhead (~0.4-0.6 us on d=5 codes).
            self.condition_opposite = self._engine.condition_shot  # type: ignore[method-assign]
        else:
            self._engine = None
            self._quiet = g.p_base_z.copy()
            pc = np.clip(self._quiet, 1e-15, 1.0 - 1e-15)
            self._quiet_weights = np.log((1.0 - pc) / pc)

        self._p_buf = self._quiet.copy()
        self._has_s_off = bool(np.any(g.factors.s_off))
        self._has_null = bool(g.U_null)
        self.reciprocal = bool(reciprocal)
        self.recip_z_iters = int(recip_z_iters)
        self.recip_x_iters = int(recip_x_iters)
        self.recip_gate_llr = float(recip_gate_llr)
        if not np.isfinite(self.recip_gate_llr) or self.recip_gate_llr < 0.0:
            raise ValueError("recip_gate_llr must be finite and nonnegative")
        self.reciprocal_engine = None
        self.joint_scorer = None
        if self.reciprocal and not self.bypass:
            if recip_z_iters < 1 or recip_x_iters < 1:
                raise ValueError("reciprocal iterations must be positive")
            def rows(matrix):
                csr = matrix.tocsr()
                return [csr.indices[a:b].tolist() for a, b in zip(csr.indptr, csr.indptr[1:])]

            xf = rows(g.x_check)
            bridges = list(zip(g.bridge_fp.tolist(), g.bridge_z.tolist(), g.bridge_p.tolist()))
            pure_x, pure_z = g.p_pure.tolist(), g.p_base_z.tolist()
            self.reciprocal_engine = ReciprocalEngine(
                xf, rows(g.zD), pure_x, pure_z, bridges, self.beta_cal, recip_z_iters, recip_x_iters
            )
            self.joint_scorer = BetheJointScorer(xf, pure_x, pure_z, bridges)

    def reciprocal_priors(self, s_x, s_z, unary_priors):
        """Propose unary-seeded reciprocal priors without mutating unary buffers."""
        if self.reciprocal_engine is None:
            return unary_priors
        return self.reciprocal_engine.propose_turbo(s_x, s_z, unary_priors)

    @property
    def quiet_priors(self) -> np.ndarray:
        return self._quiet

    @property
    def quiet_weights(self) -> np.ndarray:
        return self._quiet_weights

    @property
    def split_priors(self) -> np.ndarray:
        """Exact a-priori marginalized primary-sector probabilities (Split-Z control)."""
        g = self.graph
        out = g.p_base_z.copy()
        for u, bp in zip(g.bridge_z, g.bridge_p):
            ui = int(u)
            out[ui] = xor_prob(float(out[ui]), float(bp))
        return out

    def _preprocess_full_syndrome(self, det_row: np.ndarray) -> np.ndarray | None:
        g = self.graph
        s = np.asarray(det_row, dtype=np.uint8)
        if s.shape != g.factors.s_off.shape:
            raise ValueError("detector row shape mismatch")
        if self._has_s_off:
            s = s ^ g.factors.s_off
        if self._has_null:
            s_int = row_mask(s)
            if any((u & s_int).bit_count() & 1 for u in g.U_null):
                return None
        return np.ascontiguousarray(s, dtype=np.uint8)

    def _preprocess_syndrome(self, det_row: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        s = self._preprocess_full_syndrome(det_row)
        if s is None:
            return None
        g = self.graph
        return s[g.primary], s[g.opposite]

    def condition_opposite(self, s_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Condition directly from an opposite-sector syndrome vector `s_x` (uint8[n_x])."""
        eng = self._engine
        if eng is None:
            return self._empty_i32, self._empty_f64
        return eng.condition_shot(s_x)

    def condition_batch(self, s_x: np.ndarray) -> np.ndarray:
        """Return full priors per shot for a matrix of opposite-sector syndromes."""
        shots = np.asarray(s_x, dtype=np.uint8)
        if shots.ndim != 2 or shots.shape[1] != len(self.graph.opposite):
            raise ValueError("opposite syndrome batch shape mismatch")
        if self._engine is None:
            return np.broadcast_to(self._quiet, (len(shots), len(self._quiet))).copy()
        return self._engine.condition_batch(shots)

    def condition_shot(self, det_row: np.ndarray) -> ConditionedShot:
        """Condition from a full detector shot, returning dirty indices and updated priors."""
        t0 = perf_counter_ns()
        split = self._preprocess_syndrome(det_row)
        if split is None:
            return ConditionedShot(
                None, self._empty_i32, self._empty_f64, False, perf_counter_ns() - t0
            )
        s_z, s_x = split
        if self._engine is None:
            return ConditionedShot(
                s_z, self._empty_i32, self._empty_f64, True, perf_counter_ns() - t0
            )
        dirty, changed = self._engine.condition_shot(s_x)
        return ConditionedShot(s_z, dirty, changed, True, perf_counter_ns() - t0)

    def condition_shot_full(
        self, det_row: np.ndarray, *, copy: bool = False
    ) -> tuple[np.ndarray | None, np.ndarray, int]:
        """Update internal `p_dyn` buffer in O(|dirty|) time and return `(s_z, p_dyn, condition_ns)`."""
        t0 = perf_counter_ns()
        split = self._preprocess_syndrome(det_row)
        if split is None:
            return None, self._empty_f64, perf_counter_ns() - t0
        s_z, s_x = split
        if self._engine is not None:
            if type(s_x) is np.ndarray and s_x.dtype == np.uint8 and s_x.flags.c_contiguous:
                self._engine.condition_into(s_x, self._p_buf, False)
            else:
                self._engine.condition_into(
                    np.ascontiguousarray(s_x, dtype=np.uint8), self._p_buf, False
                )
        p_out = self._p_buf.copy() if copy else self._p_buf
        return s_z, p_out, perf_counter_ns() - t0

    def export_from_llr(self, llr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Export `(dirty_indices, p_dyn_dirty)` from an external opposite-sector posterior LLR."""
        if self._engine is None:
            return self._empty_i32, self._empty_f64
        if type(llr) is np.ndarray and llr.dtype == np.float64 and llr.flags.c_contiguous:
            return self._engine.export_from_llr(llr)
        return self._engine.export_from_llr(np.ascontiguousarray(llr, dtype=np.float64))
