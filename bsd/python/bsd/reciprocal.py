"""Two-Pass BSD (`BSD-2P`): witness-conflict-gated reciprocal two-pass decoding on `(D_Z, L_Z)`.

Resolves multi-bridge witness-sharing conflicts on the unchanged primary graph `(D_Z, L_Z)`
using at most two primary solves and single-sector message passing throughout:
  1. Pass 1 (`X -> Z` BSD & Witness-Conflict Gate):
     Runs standard single-pass `BSD` to obtain `e_Z^(1)`. Returns immediately whenever `e_Z^(1)`
     is valid, primary BP converges, and witness-promoted active columns (`p_cond^(1)(u) > p_quiet(u)`)
     touch pairwise disjoint opposite-sector witness checks (or `s_X == 0`).
  2. Pass 2 (`Z -> X -> Z` Reciprocal Conditioning):
     On witness-conflicted shots, runs bounded damped BP on `(D_Z, p_cond^(1), s_Z)` followed by
     echo-cancelled damped witness BP on `(G_X, s_X)` (`ReciprocalEngine.propose_turbo`) to export
     Pass-2 priors `p_cond^(2)(u; s_X, s_Z)` and solves `(D_Z, L_Z)` once more for `e_Z^(2)`.
  3. Pairwise Witness-Clamped Selection (`_SCORE_ITERS = 8`, `_SCORE_BETA = 1.0`):
     Returns immediately when `L_Z e_Z^(2) == L_Z e_Z^(1)`; otherwise selects between
     `{e_Z^(1), e_Z^(2)}` by physical clamped-witness Bethe log-partition `ln Z_Bethe(e_Z, s_X)`.
"""

from time import perf_counter_ns

import numpy as np

from .backends import DecodeResult, Status
from .dem import bits, row_mask

_SCORE_ITERS = 8
_SCORE_BETA = 1.0
_MAX_CLAMPED_LLR_DIFF = 60.0


def _llr_scalar(p: float) -> float:
    pc = min(max(p, 1e-12), 1.0 - 1e-12)
    return float(np.log((1.0 - pc) / pc))


class ReciprocalDecoder:
    def __init__(self, backend, name):
        self.backend = backend
        self.conditioner = backend.conditioner
        self.graph = backend.graph
        self.name = name
        self.unary_decode = backend.decode_shot
        self._logical_offset = row_mask(self.graph.factors.l_off)
        n_cols = len(self.conditioner.quiet_priors)
        self._effective = np.empty(n_cols, dtype=np.float64)

        # Precompute static primary-column -> opposite-sector X-detector incidence for O(|c|)
        # witness-overlap triggering.
        g = self.graph
        xc = g.x_check.tocsc()
        fp_xdets = [
            xc.indices[xc.indptr[fi] : xc.indptr[fi + 1]].tolist()
            for fi in range(len(g.fps))
        ]
        z_xdets: list[set[int]] = [set() for _ in range(n_cols)]
        for bi in range(len(g.bridge_z)):
            z_xdets[int(g.bridge_z[bi])].update(fp_xdets[int(g.bridge_fp[bi])])
        self._z_to_xdets: tuple[tuple[int, ...], ...] = tuple(
            tuple(sorted(s)) for s in z_xdets
        )
        z_csr = g.zD.tocsr()
        self._z_row_cols: tuple[tuple[int, ...], ...] = tuple(
            tuple(int(u) for u in z_csr.indices[z_csr.indptr[r] : z_csr.indptr[r + 1]])
            for r in range(z_csr.shape[0])
        )

        if name == "mwpm":
            self.matching_edges = {
                ((a, -1) if b is None else (a, b)): j
                for j, (a, b, _, _) in enumerate(backend.edges_meta)
            }
            self._matching_weights = np.array([edge[3] for edge in backend.edges_meta])
            # add_edge infers the detector count from the highest connected vertex.
            self._matching_checks = self.graph.zD[: backend.pm.num_detectors]
        elif name == "relay":
            from relay_bp import RelayDecoderF32

            self.relay = RelayDecoderF32

    def _has_x_conflict(self, cols, priors=None) -> bool:
        seen: set[int] = set()
        z_xdets = self._z_to_xdets
        quiet = self.conditioner.quiet_priors if priors is not None else None
        for u in cols:
            ui = int(u)
            if quiet is not None and priors[ui] <= quiet[ui]:
                continue
            for d in z_xdets[ui]:
                if d in seen:
                    return True
                seen.add(d)
        return False

    def _proposal_eligible(self, sz, unary, alt, cols0, gate: float) -> bool:
        if gate <= 0.0:
            return not np.array_equal(unary, alt)
        if gate >= _MAX_CLAMPED_LLR_DIFF:
            return False
        for u in cols0:
            ui = int(u)
            if alt[ui] < unary[ui] and _llr_scalar(float(alt[ui])) - _llr_scalar(float(unary[ui])) >= gate:
                return True
        z_rows = self._z_row_cols
        for r in np.flatnonzero(sz):
            for u in z_rows[int(r)]:
                if unary[u] < alt[u] and _llr_scalar(float(unary[u])) - _llr_scalar(float(alt[u])) >= gate:
                    return True
        return False

    def matching_solve(self, syndrome, priors):
        b = self.backend
        quiet = self.conditioner.quiet_priors
        dirty = np.flatnonzero(priors != quiet)
        try:
            pm = b.pm
            if b._has_fast_weights:
                dirty_i64 = dirty.astype(np.int64, copy=False)
                if dirty_i64.size:
                    probs = np.clip(priors[dirty_i64], 1e-15, 1.0 - 1e-15)
                    b._ug.set_edge_weights_by_index(dirty_i64, np.log((1.0 - probs) / probs))
                try:
                    edges = pm.decode_to_edges_array(syndrome)
                finally:
                    if dirty_i64.size:
                        b._ug.set_edge_weights_by_index(dirty_i64, self._matching_weights[dirty_i64])
            else:
                if dirty.size:
                    probs = np.clip(priors[dirty], 1e-15, 1.0 - 1e-15)
                    weights = self._matching_weights.copy()
                    weights[dirty] = np.log((1.0 - probs) / probs)
                    pm = pm.from_check_matrix(
                        self._matching_checks,
                        weights=weights,
                        faults_matrix=self.graph.zL,
                        use_virtual_boundary_node=True,
                        merge_strategy="replace",
                    )
                edges = pm.decode_to_edges_array(syndrome)
            cols = [
                self.matching_edges[(a, v) if v == -1 or a <= v else (v, a)]
                for a, v in edges
            ]
        except ValueError as exc:
            return DecodeResult(status=Status.INVALID_SYNDROME, diagnostic={"error": repr(exc)}), None
        return self.finish(syndrome, cols, (), DecodeResult(diagnostic={"dirty_count": len(dirty)}))

    def finish(self, syndrome, cols, gauge, result, *, canonical=False):
        checks, logical = 0, self._logical_offset
        indices = memoryview(cols) if canonical else cols
        for u in indices:
            detectors, observables = self.graph.z_labels[u]
            checks ^= detectors
            logical ^= observables
        if checks != row_mask(syndrome):
            result.status = Status.INVALID_SYNDROME
            return result, None
        for u in gauge:
            logical ^= self.graph.z_ls[u]
        result.pred_obs = bits(logical, self.backend.nl)
        if canonical and not len(gauge):
            return result, cols
        parity = []
        for u in sorted((*indices, *gauge)):
            if parity and parity[-1] == u:
                parity.pop()
            else:
                parity.append(u)
        return result, parity

    def solve(self, sz, priors):
        b, g = self.backend, self.graph
        gauge = np.flatnonzero(priors > 0.5)
        syndrome = sz
        if gauge.size:
            syndrome = sz.copy()
            for u in gauge:
                for r in g.z_supps[int(u)]:
                    syndrome[r] ^= 1
            if not syndrome.any():
                # Zero-residual solution: hard decisions `p > 0.5` directly satisfy `D_Z h = s_Z`.
                cols = [int(u) for u in gauge]
                logical = self._logical_offset
                for u in cols:
                    logical ^= g.z_ls[u]
                res = DecodeResult(
                    pred_obs=bits(logical, b.nl),
                    status=Status.OK_VALID,
                    work_units=0,
                    diagnostic={"bp_converged": True, "bp_solved": True},
                )
                return res, cols

        if self.name == "mwpm":
            return self.matching_solve(sz, priors)

        p = self._effective
        np.clip(priors, 1e-12, 0.499999, out=p)
        if gauge.size:
            p[gauge] = np.clip(1.0 - priors[gauge], 1e-12, 0.499999)
        result = DecodeResult()
        if not syndrome.any():
            result.work_units = 0
            result.diagnostic["bp_converged"] = True
            return self.finish(syndrome, (), gauge, result)

        if self.name == "bposd":
            b.bposd.update_channel_probs(p.tolist())
            cols = np.flatnonzero(b.bposd.decode(syndrome)).view(np.uintp)
            result.work_units = int(b.bposd.iter)
            result.diagnostic["bp_converged"] = bool(b.bposd.converge)
        elif self.name == "relay":
            if b._persistent_relay is not None:
                b._persistent_relay.set_error_priors(np.ascontiguousarray(p, dtype=np.float64))
                decoded = b._persistent_relay.decode_detailed(syndrome)
            else:
                decoded = self.relay(b._relay_checks, p, **b.relay_cfg).decode_detailed(syndrome)
            result.work_units = int(decoded.iterations)
            result.diagnostic["bp_converged"] = bool(decoded.success)
            if not decoded.success:
                result.status = Status.INVALID_SYNDROME
                return result, None
            cols = np.flatnonzero(decoded.decoding).view(np.uintp)
        else:
            if b._persistent_tess is not None:
                dirty = np.flatnonzero(p != b._quiet_clipped).astype(np.int64, copy=False)
                cols, low = b._persistent_tess.decode_with_probability_updates(
                    syndrome.astype(bool, copy=False),
                    dirty,
                    np.ascontiguousarray(p[dirty], dtype=np.float64),
                )
                low = bool(low)
            else:
                decoder = b._compile_tesseract(p)
                decoder.decode(syndrome)
                cols = decoder.predicted_errors_buffer
                low = bool(decoder.low_confidence_flag)
            result.diagnostic["low_confidence_flag"] = low
            if not len(cols):
                result.status = Status.RESOURCE_CAPPED
                return result, None
            if low:
                result.status = Status.OK_LOW_CONFIDENCE
        return self.finish(
            syndrome, cols, gauge, result, canonical=self.name in ("bposd", "relay")
        )

    def _score_pair(self, sx, cols0, cols1) -> float:
        delta, _, _ = self.conditioner.joint_scorer.score_pair_fast(
            sx, cols0, cols1, _SCORE_ITERS, _SCORE_BETA
        )
        return float(delta)

    def _fold_z0_and_choose(self, baseline, alternate, rel_delta: float, best_lm: int):
        factors = self.graph.factors
        base_lm = row_mask(baseline.pred_obs)
        if len(factors.Z_0) <= 1 or np.isnan(rel_delta):
            if best_lm == base_lm:
                return baseline
            out = alternate if alternate is not None else baseline
            out.pred_obs = bits(best_lm, self.backend.nl)
            return out
        if np.isposinf(rel_delta):
            a_val, b_val = -np.inf, 0.0
        elif np.isneginf(rel_delta):
            a_val, b_val = 0.0, -np.inf
        else:
            a_val, b_val = 0.0, rel_delta
        scores: dict[int, float] = {}
        for lm_raw, val in ((base_lm, a_val), (best_lm, b_val)):
            word = lm_raw ^ factors.ell_0_mle
            for logical, prob in factors.Z_0.items():
                target = word ^ logical
                joint = val + np.log(float(prob))
                scores[target] = float(np.logaddexp(scores.get(target, -np.inf), joint))
        best = max(sorted(scores), key=scores.get)
        if scores[best] > scores.get(base_lm, -np.inf) + 1e-9:
            chosen = alternate if (alternate is not None and b_val > a_val + 1e-9) else baseline
            chosen.pred_obs = bits(best, self.backend.nl)
            return chosen
        return baseline

    def arbitrate(self, sx, baseline, alternate, cols0, cols1):
        """Two-candidate physical clamped-Bethe comparison (with GF(2) feasibility check)."""
        delta = self._score_pair(sx, cols0, cols1)
        if np.isnan(delta):
            return baseline
        accept = bool(np.isposinf(delta) or (np.isfinite(delta) and delta > 0.0))
        if len(self.graph.factors.Z_0) <= 1:
            return alternate if accept else baseline
        return self._fold_z0_and_choose(baseline, alternate, delta, row_mask(alternate.pred_obs))

    def decode(self, det_row):
        started = perf_counter_ns()
        c = self.conditioner
        s_full = c._preprocess_full_syndrome(det_row)
        if s_full is None:
            return DecodeResult(
                status=Status.ABSTAINED, diagnostic={"condition_ns": perf_counter_ns() - started}
            )
        g = self.graph
        sz = s_full[g.primary]
        sx = s_full[g.opposite]
        if not sz.any():
            return self.unary_decode(det_row)

        gate = c.recip_gate_llr
        active_x = bool(sx.any())
        if not active_x:
            res0 = self.unary_decode(det_row)
            if gate >= _MAX_CLAMPED_LLR_DIFF or res0.status in (
                Status.OK_VALID,
                Status.OK_LOW_CONFIDENCE,
            ):
                return res0
            priors = c._p_buf
            c._engine.condition_into(sx, priors, False)
            baseline, cols0 = res0, None
            solved = perf_counter_ns()
            info = {"condition_ns": solved - started, "backend_ns": 0}
        else:
            priors = c._p_buf
            c._engine.condition_into(sx, priors, False)
            conditioned = perf_counter_ns()
            baseline, cols0 = self.solve(sz, priors)
            solved = perf_counter_ns()
            info = {"condition_ns": conditioned - started, "backend_ns": solved - conditioned}

        if gate >= _MAX_CLAMPED_LLR_DIFF:
            info["reciprocal_ns"] = perf_counter_ns() - solved
            baseline.diagnostic.update(info)
            return baseline

        bp_conv = True
        if cols0 is not None:
            bp_conv = bool(baseline.diagnostic.get("bp_converged", True))
            if bp_conv and not self._has_x_conflict(cols0, priors):
                info["reciprocal_ns"] = perf_counter_ns() - solved
                baseline.diagnostic.update(info)
                return baseline

        t_tb0 = perf_counter_ns()
        p_turbo = c.reciprocal_engine.propose_turbo(sx, sz, priors)
        t_tb1 = perf_counter_ns()
        recip_ns = t_tb1 - t_tb0

        if cols0 is not None and gate > 0.0 and not self._proposal_eligible(
            sz, priors, p_turbo, cols0, gate
        ):
            info["reciprocal_ns"] = recip_ns
            baseline.diagnostic.update(info)
            return baseline

        try:
            alt_tb, cols_tb = self.solve(sz, p_turbo)
        except (RuntimeError, ValueError) as exc:
            info["reciprocal_ns"] = recip_ns
            info["second_solve_ns"] = perf_counter_ns() - t_tb1
            info["second_status"] = Status.RUNTIME_ERROR.name
            info["second_error"] = repr(exc)
            baseline.diagnostic.update(info)
            return baseline
        second_solve_ns = perf_counter_ns() - t_tb1
        info["reciprocal_ns"] = recip_ns
        info["second_solve_ns"] = second_solve_ns
        info["second_status"] = alt_tb.status.name

        if cols_tb is None:
            baseline.diagnostic.update(info)
            return baseline
        if cols0 is None:
            info["unary_recovered"] = True
            alt_tb.diagnostic.update(info)
            return alt_tb
        if np.array_equal(alt_tb.pred_obs, baseline.pred_obs):
            baseline.diagnostic.update(info)
            return baseline

        t_arb = perf_counter_ns()
        out = self.arbitrate(sx, baseline, alt_tb, [int(u) for u in cols0], [int(u) for u in cols_tb])
        info["arbitration_ns"] = perf_counter_ns() - t_arb
        out.diagnostic.update(info)
        return out


BSD2PDecoder = ReciprocalDecoder
