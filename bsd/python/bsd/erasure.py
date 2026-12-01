"""Heralded 4-outcome erasure extraction via `stim.FlipSimulator` and Rust `ErasureEngine`."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np
import stim

from ._bsd import ErasureEngine
from .backends import DecodeResult, Status
from .dem import (
    Factors,
    circuit_dem,
    dem_to_canonical_matrices,
    herald_sites,
    mask,
    matrix_supports,
    preprocess_dem_factors,
    sparse_from_supports as matrix,
    supp_tuple,
)


@dataclass(frozen=True)
class ErasureChannel:
    flags: tuple[int, ...]
    syndrome_rows: tuple[int, ...]
    flag_priors: tuple[float, ...]
    x_responses: tuple[tuple[int, int], ...]
    z_responses: tuple[tuple[int, int], ...]
    choices: tuple[tuple[tuple[int, int, float], ...], ...]
    residual_circuit: stim.Circuit
    extraction_ns: int


def extract_erasure_channel(circuit: stim.Circuit) -> ErasureChannel:
    """Replay all single-site X and Z responses together in one batched `stim.FlipSimulator`."""
    started = perf_counter_ns()
    flat = circuit.flattened()
    flags, flag_priors = herald_sites(flat)
    flag_set = set(flags)
    rows = tuple(d for d in range(flat.num_detectors) if d not in flag_set)

    sim = stim.FlipSimulator(
        batch_size=2 * len(flags),
        num_qubits=flat.num_qubits,
        disable_stabilizer_randomization=True,
    )
    residual = stim.Circuit()
    gate_info: dict[str, stim.GateData] = {}
    zero_record = np.zeros((1, (2 * len(flags) + 7) // 8), dtype=np.uint8)
    det = 0
    lane = 0

    site_pauli_probs: list[tuple[float, float, float, float]] = []

    for inst in flat:
        gate = inst.name
        if gate in ("HERALDED_ERASE", "HERALDED_PAULI_CHANNEL_1"):
            targets = inst.targets_copy()
            if gate == "HERALDED_ERASE":
                zero_erase = stim.CircuitInstruction(gate, targets, [0])
                cond_pi = (0.25, 0.25, 0.25, 0.25)
            else:
                zero_erase = stim.CircuitInstruction(gate, targets, [0, 0, 0, 0])
                p_i, p_x, p_y, p_z = [float(a) for a in inst.gate_args_copy()]
                p_sum = p_i + p_x + p_y + p_z
                cond_pi = (
                    (p_i / p_sum, p_x / p_sum, p_y / p_sum, p_z / p_sum)
                    if p_sum > 0.0
                    else (1.0, 0.0, 0.0, 0.0)
                )
            sim.append_measurement_flips(np.broadcast_to(zero_record, (len(targets), zero_record.shape[1])))
            residual.append(zero_erase)
            for target in targets:
                sim.set_pauli_flip("X", qubit_index=target.value, instance_index=lane)
                sim.set_pauli_flip("Z", qubit_index=target.value, instance_index=lane + 1)
                site_pauli_probs.append(cond_pi)
                lane += 2
        else:
            if gate == "DETECTOR":
                is_flag = det in flag_set
                det += 1
                if is_flag:
                    continue
            residual.append(inst)
            if gate in ("QUBIT_COORDS", "SHIFT_COORDS", "TICK"):
                continue
            info = gate_info.get(gate)
            if info is None:
                info = stim.gate_data(gate)
                gate_info[gate] = info
            if info.produces_measurements and info.is_noisy_gate:
                sim.do(stim.CircuitInstruction(gate, inst.targets_copy(), []))
            elif not info.is_noisy_gate:
                sim.do(inst)

    assert lane == 2 * len(flags)
    detector_flips = sim.get_detector_flips(bit_packed=True)
    assert sim.num_detectors == len(rows)
    syndrome_flips = np.unpackbits(detector_flips, axis=1, count=lane, bitorder="little")
    detector_packed = np.packbits(syndrome_flips.T, bitorder="little", axis=1)
    logical_packed = np.packbits(sim.get_observable_flips().T, bitorder="little", axis=1)
    detector_masks = [int.from_bytes(row, "little") for row in detector_packed]
    logical_masks = [int.from_bytes(row, "little") for row in logical_packed]

    x_responses: list[tuple[int, int]] = []
    z_responses: list[tuple[int, int]] = []
    choices: list[tuple[tuple[int, int, float], ...]] = []
    for k, i in enumerate(range(0, lane, 2)):
        dx, dz = detector_masks[i], detector_masks[i + 1]
        lx, lz = logical_masks[i], logical_masks[i + 1]
        x_responses.append((dx, lx))
        z_responses.append((dz, lz))
        pi_i, pi_x, pi_y, pi_z = site_pauli_probs[k]
        agg: dict[tuple[int, int], float] = {}
        for key_o, prob_o in (
            ((0, 0), pi_i),
            ((dx, lx), pi_x),
            ((dz, lz), pi_z),
            ((dx ^ dz, lx ^ lz), pi_y),
        ):
            if prob_o > 0.0:
                agg[key_o] = agg.get(key_o, 0.0) + prob_o
        choices.append(tuple((d, l, prob_o) for (d, l), prob_o in sorted(agg.items())))

    return ErasureChannel(
        flags=flags,
        syndrome_rows=rows,
        flag_priors=flag_priors,
        x_responses=tuple(x_responses),
        z_responses=tuple(z_responses),
        choices=tuple(choices),
        residual_circuit=residual,
        extraction_ns=perf_counter_ns() - started,
    )


class BSDErasureConditioner:
    """Zero-allocation per-shot erasure prior exporter wrapping Rust `ErasureEngine`."""

    def __init__(self, circuit: stim.Circuit):
        self.channel = extract_erasure_channel(circuit)
        self.flags = np.asarray(self.channel.flags, dtype=np.intp)
        self.syndrome_rows = np.asarray(self.channel.syndrome_rows, dtype=np.intp)
        self.residual_dem = circuit_dem(self.channel.residual_circuit, approximate_disjoint_errors=True)
        self.D, self.L, self.p = dem_to_canonical_matrices(self.residual_dem)
        self.factors: Factors = preprocess_dem_factors(self.D, self.L, self.p)

        col_lookup: dict[tuple[int, int], int] = {}
        self.col_supps = matrix_supports(self.factors.D)
        self.col_ls = [mask(ls) for ls in matrix_supports(self.factors.L)]
        for idx, (ds, lm) in enumerate(zip(self.col_supps, self.col_ls)):
            col_lookup.setdefault((mask(ds), lm), idx)

        extra_lookup: dict[tuple[int, int], int] = {}
        self.extra_generators: list[tuple[tuple[int, ...], int]] = []

        def map_gen(resp: tuple[int, int]) -> tuple[int, int]:
            dm, lm = resp
            if dm == 0 and lm == 0:
                return -1, -1
            if resp in col_lookup:
                return col_lookup[resp], -1
            gid = extra_lookup.get(resp)
            if gid is None:
                gid = len(self.extra_generators)
                extra_lookup[resp] = gid
                self.extra_generators.append((supp_tuple(dm), lm))
            return -1, gid

        n_flags = len(self.flags)
        x_static = np.full(n_flags, -1, dtype=np.int32)
        z_static = np.full(n_flags, -1, dtype=np.int32)
        x_extra = np.full(n_flags, -1, dtype=np.int32)
        z_extra = np.full(n_flags, -1, dtype=np.int32)
        for k in range(n_flags):
            x_static[k], x_extra[k] = map_gen(self.channel.x_responses[k])
            z_static[k], z_extra[k] = map_gen(self.channel.z_responses[k])

        self._engine = ErasureEngine(
            n_flags,
            len(self.factors.p),
            len(self.extra_generators),
            x_static,
            z_static,
            x_extra,
            z_extra,
            np.ascontiguousarray(self.factors.p, dtype=np.float64),
        )
        self._p_buf = self.factors.p.copy()

    def condition_shot(
        self, det_row: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[tuple[int, ...], int]]]:
        """Return `(s_resid, p_dyn, dirty_flags_fired, extra_p05_generators)` for a detector shot."""
        det = np.asarray(det_row, dtype=np.uint8)
        flag_bits = np.ascontiguousarray(det[self.flags], dtype=np.uint8)
        s_resid = det[self.syndrome_rows] ^ self.factors.s_off
        extra_ids = self._engine.condition_into(flag_bits, self._p_buf, False)
        extra_gens = [self.extra_generators[int(g)] for g in extra_ids]
        return s_resid, self._p_buf, flag_bits, extra_gens

    def choices_for_shot(self, det_row: np.ndarray) -> tuple[tuple[tuple[int, int, float], ...], ...]:
        """Exact 4-outcome `(d_mask, l_mask, prob)` distributions for all fired erasure flags."""
        det = np.asarray(det_row, dtype=np.uint8)
        return tuple(self.channel.choices[int(j)] for j in np.flatnonzero(det[self.flags]))


class BSDErasureMWPM:
    """Compilation-free 4-outcome BSD-Erasure front-end paired with persistent in-place MWPM."""

    def __init__(self, circuit: stim.Circuit):
        from .dem import classify_css_sectors, xor_prob
        from ._bsd import CavityEngine

        self.nl = circuit.num_observables
        self.channel = extract_erasure_channel(circuit)
        self.flags = np.asarray(self.channel.flags, dtype=np.intp)
        self.syndrome_rows = np.asarray(self.channel.syndrome_rows, dtype=np.intp)
        res_dem = self.channel.residual_circuit.detector_error_model(
            approximate_disjoint_errors=True, ignore_decomposition_failures=True
        )
        p_full, o_full, _ = classify_css_sectors(circuit)
        row_pos = {int(r): idx for idx, r in enumerate(self.channel.syndrome_rows)}
        primary = [row_pos[int(d)] for d in p_full]
        opposite = [row_pos[int(d)] for d in o_full]
        self.primary = np.asarray(primary, dtype=np.intp)
        self.opposite = np.asarray(opposite, dtype=np.intp)
        self.n_z = len(primary)
        self.n_x = len(opposite)

        D, L, p = dem_to_canonical_matrices(res_dem)
        f = preprocess_dem_factors(D, L, p)
        self.factors = f

        zx = {int(d): i for i, d in enumerate(primary)}
        xx = {int(d): i for i, d in enumerate(opposite)}
        supports = matrix_supports(f.D)
        logicals = matrix_supports(f.L)

        self.z_labels: list[tuple[int, int]] = []
        z_at: dict[tuple[int, int], int] = {}
        p_base: list[float] = []
        pure_x: list[tuple[int, float]] = []
        bridges: list[tuple[int, int, float]] = []

        def z_col(zm: int, lm: int) -> int:
            k = (zm, lm)
            if k not in z_at:
                z_at[k] = len(self.z_labels)
                self.z_labels.append(k)
                p_base.append(0.0)
            return z_at[k]

        for ds, ls, prob in zip(supports, logicals, f.p):
            zm = mask(zx[d] for d in ds if d in zx)
            xm = mask(xx[d] for d in ds if d in xx)
            lm = mask(ls)
            if xm and not zm:
                pure_x.append((xm, float(prob)))
            elif xm:
                bridges.append((xm, z_col(zm, lm), float(prob)))
            else:
                u = z_col(zm, lm)
                p_base[u] = xor_prob(p_base[u], float(prob))

        # Project each 4-outcome erasure site onto primary column and opposite footprint
        prim_set = set(zx.keys())
        opp_set = set(xx.keys())
        erasure_fps: set[int] = set()
        raw_sites: list[tuple[int, int, float, float, float, float]] = []
        for outcomes in self.channel.choices:
            proj: dict[tuple[int, int, int], float] = {}
            nz_z: set[tuple[int, int]] = set()
            nz_x: set[int] = set()
            for dm, lm, prob in outcomes:
                ds_o = supp_tuple(dm)
                zp = mask(zx[d] for d in ds_o if d in prim_set)
                xp = mask(xx[d] for d in ds_o if d in opp_set)
                proj[(zp, lm, xp)] = proj.get((zp, lm, xp), 0.0) + float(prob)
                if zp:
                    nz_z.add((zp, lm))
                if xp:
                    nz_x.add(xp)
            z_key = next(iter(nz_z)) if nz_z else None
            x_key = next(iter(nz_x)) if nz_x else 0
            u_idx = z_col(*z_key) if z_key is not None else -1
            if x_key:
                erasure_fps.add(x_key)
            pi00 = proj.get((0, 0, 0), 0.0)
            pi10 = proj.get((z_key[0], z_key[1], 0), 0.0) if z_key else 0.0
            pi01 = proj.get((0, 0, x_key), 0.0) if x_key else 0.0
            pi11 = proj.get((z_key[0], z_key[1], x_key), 0.0) if (z_key and x_key) else 0.0
            raw_sites.append((u_idx, x_key, pi00, pi10, pi01, pi11))

        self.z_supps = [supp_tuple(dm) for dm, _ in self.z_labels]
        self.z_ls = [int(lm) for _, lm in self.z_labels]
        self.p_base_z = np.asarray(p_base, dtype=np.float64)

        self.fps = tuple(sorted({x for x, _ in pure_x} | {x for x, _, _ in bridges} | erasure_fps))
        fp_at = {fp: i for i, fp in enumerate(self.fps)}
        n_fp = len(self.fps)
        p_pure = np.zeros(n_fp, dtype=np.float64)
        p_marg = np.zeros(n_fp, dtype=np.float64)
        by_z: list[list[int]] = [[] for _ in range(len(self.z_labels))]
        for x, prob in pure_x:
            fi = fp_at[x]
            p_pure[fi] = p_marg[fi] = xor_prob(p_pure[fi], prob)
        for j, (x, u, prob) in enumerate(bridges):
            fi = fp_at[x]
            p_marg[fi] = xor_prob(p_marg[fi], prob)
            by_z[u].append(j)

        self.site_z = np.asarray([s[0] for s in raw_sites], dtype=np.int32)
        self.site_fp = np.asarray([fp_at[s[1]] if s[1] else -1 for s in raw_sites], dtype=np.int32)
        self.site_pi = np.asarray([(s[2], s[3], s[4], s[5]) for s in raw_sites], dtype=np.float64).reshape(
            -1, 4
        )
        self.site_qx = self.site_pi[:, 2] + self.site_pi[:, 3]
        self.site_is_uniform = np.all(np.abs(self.site_pi - 0.25) < 1e-12, axis=1)

        # Static opposite-sector cavity engine for residual background coupling
        self._x_check = matrix((supp_tuple(fp) for fp in self.fps), self.n_x).tocsr()
        self._n_fp = n_fp
        self._p_pure = p_pure
        self._p_marg = p_marg
        p_clip = np.clip(p_marg, 1e-15, 1.0 - 1e-15)
        self._x_w = np.log1p(-p_clip) - np.log(p_clip)
        self._b_fp = np.asarray([fp_at[x] for x, _, _ in bridges], dtype=np.int32)
        self._b_z = np.asarray([u for _, u, _ in bridges], dtype=np.int32)
        self._b_p = np.asarray([prob for _, _, prob in bridges], dtype=np.float64)
        self._b_ptr = np.asarray([0, *np.cumsum([len(items) for items in by_z])], dtype=np.int32)
        self._b_by_z = np.asarray([j for items in by_z for j in items], dtype=np.int32)
        self._cavity_cls = CavityEngine
        self._cavity = CavityEngine(
            self.n_x,
            n_fp,
            len(self.z_labels),
            np.ascontiguousarray(self._x_check.indptr, dtype=np.int32),
            np.ascontiguousarray(self._x_check.indices, dtype=np.int32),
            np.ascontiguousarray(self._x_w, dtype=np.float64),
            np.ascontiguousarray(self._p_pure, dtype=np.float64),
            np.ascontiguousarray(self.p_base_z, dtype=np.float64),
            self._b_fp,
            self._b_z,
            self._b_p,
            self._b_ptr,
            self._b_by_z,
            1.0,
            0.5,
            10,
            10,
            0.05,
        )
        self._quiet = np.asarray(self._cavity.quiet, dtype=np.float64)
        self._p_buf = self._quiet.copy()

        # Instantiate persistent primary matching graph
        import pymatching

        self.pm = pymatching.Matching()
        self.edges_meta = []
        for j, (rows, lm, prob) in enumerate(zip(self.z_supps, self.z_ls, self._quiet)):
            fids = {b for b in range(self.nl) if (lm >> b) & 1}
            pc = float(np.clip(prob, 1e-15, 1.0 - 1e-15))
            w = float(np.log((1.0 - pc) / pc))
            if len(rows) == 1:
                self.pm.add_boundary_edge(rows[0], fault_ids=fids, weight=w, merge_strategy="replace")
                self.edges_meta.append((rows[0], None, fids, w))
            else:
                self.pm.add_edge(rows[0], rows[1], fault_ids=fids, weight=w, merge_strategy="replace")
                self.edges_meta.append((rows[0], rows[1], fids, w))
        self.pm.ensure_num_fault_ids(self.nl)
        self._quiet_w = np.array([e[3] for e in self.edges_meta], dtype=np.float64)
        self._ug = getattr(self.pm, "_matching_graph", None)
        self._has_fast = hasattr(self._ug, "set_edge_weights_by_index")
        if self._has_fast:
            _ = self.pm.decode(np.zeros(self.n_z, dtype=np.uint8))

    def decode_shot(self, det_row: np.ndarray) -> DecodeResult:
        s_res = det_row[self.syndrome_rows] ^ self.factors.s_off
        sz = s_res[self.primary]
        sx = s_res[self.opposite]
        fired = np.flatnonzero(det_row[self.flags])
        all_uniform = len(fired) == 0 or bool(np.all(self.site_is_uniform[fired]))
        if not np.any(sz) and all_uniform:
            return DecodeResult(pred_obs=self.factors.l_off.copy(), status=Status.OK_VALID)

        # 1. Opposite-sector conditioning incorporating fired erasure opposite-sector probabilities
        sx_c = np.ascontiguousarray(sx, dtype=np.uint8)
        all_half_qx = len(fired) == 0 or bool(
            np.all((self.site_fp[fired] < 0) | (np.abs(self.site_qx[fired] - 0.5) < 1e-12))
        )
        mod_map: dict[int, float] = {}
        cav_map: dict[int, float] = {}
        if all_half_qx and hasattr(self._cavity, "condition_shot_erased_with_cav"):
            if len(fired):
                fps_raw = self.site_fp[fired]
                fps = np.unique(fps_raw[fps_raw >= 0]).astype(np.int32)
            else:
                fps = np.empty(0, dtype=np.int32)
            if len(fps):
                dirty_c, p_c, cav_r_arr = self._cavity.condition_shot_erased_with_cav(sx_c, fps)
                for fi, cr in zip(fps.tolist(), cav_r_arr.tolist()):
                    cav_map[fi] = cr
            else:
                dirty_c, p_c = self._cavity.condition_shot(sx_c)
            for idx, prob in zip(dirty_c.tolist(), p_c.tolist()):
                mod_map[idx] = prob
        else:
            fired_fp_qx: dict[int, float] = {}
            for h in fired.tolist():
                fi = int(self.site_fp[h])
                if fi >= 0:
                    qx = float(self.site_qx[h])
                    cur = fired_fp_qx.get(fi, 0.0)
                    fired_fp_qx[fi] = cur * (1.0 - qx) + (1.0 - cur) * qx

            if not fired_fp_qx:
                dirty_c, p_c = self._cavity.condition_shot(sx_c)
            else:
                p_pure_s = self._p_pure.copy()
                p_marg_s = self._p_marg.copy()
                for fi, qx in fired_fp_qx.items():
                    p_pure_s[fi] = p_pure_s[fi] * (1.0 - qx) + (1.0 - p_pure_s[fi]) * qx
                    p_marg_s[fi] = p_marg_s[fi] * (1.0 - qx) + (1.0 - p_marg_s[fi]) * qx
                p_c_clip = np.clip(p_marg_s, 1e-15, 1.0 - 1e-15)
                x_w_s = np.log1p(-p_c_clip) - np.log(p_c_clip)
                x_w_s[np.abs(p_marg_s - 0.5) < 1e-12] = 0.0
                cav_dyn = self._cavity_cls(
                    self.n_x,
                    self._n_fp,
                    len(self.z_labels),
                    np.ascontiguousarray(self._x_check.indptr, dtype=np.int32),
                    np.ascontiguousarray(self._x_check.indices, dtype=np.int32),
                    np.ascontiguousarray(x_w_s, dtype=np.float64),
                    np.ascontiguousarray(p_pure_s, dtype=np.float64),
                    np.ascontiguousarray(self.p_base_z, dtype=np.float64),
                    self._b_fp,
                    self._b_z,
                    self._b_p,
                    self._b_ptr,
                    self._b_by_z,
                    1.0,
                    0.5,
                    10,
                    10,
                    0.05,
                )
                dirty_c, p_c = cav_dyn.condition_shot(sx_c)
                cav_quiet = np.asarray(cav_dyn.quiet, dtype=np.float64)
                diff_idx = np.flatnonzero(np.abs(cav_quiet - self._quiet) > 1e-12)
                for idx in diff_idx.tolist():
                    mod_map[idx] = float(cav_quiet[idx])
                if not all_uniform:
                    _, raw_cav = cav_dyn.damped_sp(sx_c)
                    for fi in fired_fp_qx:
                        cav_map[fi] = float(np.exp(np.clip(raw_cav[fi], -12.0, 12.0)))
            for idx, prob in zip(dirty_c.tolist(), p_c.tolist()):
                mod_map[idx] = prob

        # 2. Fold fired 4-outcome erasure sites via exact Eq. (eq:four_outcome_marg)
        fired_by_fp: dict[int, list[int]] = {}
        if not all_uniform:
            for h in fired.tolist():
                fi = int(self.site_fp[h])
                if fi >= 0:
                    fired_by_fp.setdefault(fi, []).append(h)

        for h in fired.tolist():
            u = int(self.site_z[h])
            if u < 0:
                continue
            if self.site_is_uniform[h]:
                mod_map[u] = 0.5
            else:
                pi00, pi10, pi01, pi11 = self.site_pi[h]
                fi = int(self.site_fp[h])
                if fi < 0:
                    p_site = pi10 + pi11
                else:
                    c_other = float(self._p_marg[fi])
                    for h2 in fired_by_fp.get(fi, ()):
                        if h2 != h:
                            q2 = float(self.site_qx[h2])
                            c_other = c_other * (1.0 - q2) + (1.0 - c_other) * q2
                    cf = cav_map.get(fi, 1.0)
                    eh = (1.0 - c_other) + c_other * cf
                    oh = (1.0 - c_other) * cf + c_other
                    den = (pi00 + pi10) * eh + (pi01 + pi11) * oh
                    p_site = (pi10 * eh + pi11 * oh) / den if den > 0.0 else (pi10 + pi11)
                cur = mod_map.get(u, float(self._quiet[u]))
                mod_map[u] = cur * (1.0 - p_site) + (1.0 - cur) * p_site

        if mod_map:
            idx_arr = np.fromiter(mod_map.keys(), dtype=np.int64, count=len(mod_map))
            p_arr = np.clip(
                np.fromiter(mod_map.values(), dtype=np.float64, count=len(mod_map)), 1e-15, 1.0 - 1e-15
            )
            w_arr = np.log((1.0 - p_arr) / p_arr)
            if self._has_fast:
                self._ug.set_edge_weights_by_index(idx_arr, w_arr)
                try:
                    pred = np.asarray(self.pm.decode(sz), dtype=np.uint8) ^ self.factors.l_off
                finally:
                    self._ug.set_edge_weights_by_index(idx_arr, self._quiet_w[idx_arr])
            else:
                try:
                    for j, w in zip(idx_arr.tolist(), w_arr.tolist()):
                        a, b, fids, _ = self.edges_meta[j]
                        if b is None:
                            self.pm.add_boundary_edge(a, fault_ids=fids, weight=w, merge_strategy="replace")
                        else:
                            self.pm.add_edge(a, b, fault_ids=fids, weight=w, merge_strategy="replace")
                    pred = np.asarray(self.pm.decode(sz), dtype=np.uint8) ^ self.factors.l_off
                finally:
                    for j in idx_arr.tolist():
                        a, b, fids, wq = self.edges_meta[j]
                        if b is None:
                            self.pm.add_boundary_edge(a, fault_ids=fids, weight=wq, merge_strategy="replace")
                        else:
                            self.pm.add_edge(a, b, fault_ids=fids, weight=wq, merge_strategy="replace")
        else:
            pred = np.asarray(self.pm.decode(sz), dtype=np.uint8) ^ self.factors.l_off
        return DecodeResult(pred_obs=pred, status=Status.OK_VALID)
