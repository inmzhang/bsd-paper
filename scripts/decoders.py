"""Primary decoders and baselines used in Figures 2 to 6."""

from __future__ import annotations
from time import perf_counter_ns
from typing import Any

import numpy as np
import stim
from bsd import (
    BSDBPOSD,
    BSDErasureMWPM,
    BSDChromobius,
    BSDMWPM,
    BSDRelayBP,
    BSDTesseract,
    DecodeResult,
    Status,
    build_sector_graph,
    dem_to_canonical_matrices,
    matrices_to_dem,
    preprocess_dem_factors,
)
from bsd.dem import mask, matrix_supports, supp_tuple
from bsd.erasure import extract_erasure_channel
from circuits import CircuitSpec

DEFAULT_BETA = {"surface": 1.0, "color": 1.0, "bb": 0.8, "erasure": 1.0}
DEFAULT_T = 10
# Official Tesseract short-beam preset from Beni et al. (arXiv:2503.10988) & quantumlib/tesseract-decoder README
TESSERACT_CFG = dict(
    det_beam=15,
    pqlimit=200_000,
    beam_climbing=True,
    no_revisit_dets=True,
    num_det_orders=16,
    seed=2384753,
    merge_errors=False,
)
BSD_TESSERACT_CFG = dict(det_beam=15, pqlimit=200_000, beam_climbing=True, num_det_orders=16, seed=2384753)
# Standard Relay-BP-5 setup from Müller et al. (arXiv:2506.01779):
#   T_0 = 80, R = 601 (1 pre-leg + 600 relay legs), T_r = 60, S = 5, gamma_0 = 0.125,
#   gamma_dist_interval = [-0.24, 0.66] (gross / BB72) or [-0.161, 0.815] (two-gross / BB288).
BPOSD_CFG = dict(max_iter=100, order=10)


def relay_cfg_for(circuit_key: str) -> dict[str, Any]:
    gdi = (-0.161, 0.815) if circuit_key == "bb288" else (-0.24, 0.66)
    return dict(
        pre_iter=80,
        num_sets=600,
        set_max_iter=60,
        stop_nconv=5,
        gamma0=0.125,
        gamma_dist_interval=gdi,
        seed=0,
    )


class BatchableDecoder:
    """Uniform interface returning `(pred_obs: uint8[N, nl], status_counts: dict, shot_ns: int64[N] | None)`."""

    has_fast_batch: bool = False

    def decode_shot(self, det_row: np.ndarray) -> DecodeResult:
        raise NotImplementedError

    def decode_batch(
        self, dets: np.ndarray, *, record_times: bool = False
    ) -> tuple[np.ndarray, dict[str, int], np.ndarray | None]:
        n = dets.shape[0]
        nl = self.nl
        preds = np.zeros((n, nl), dtype=np.uint8)
        counts = {"ok": 0, "low_conf": 0, "invalid": 0, "abstained": 0, "capped": 0, "error": 0}
        times = np.empty(n, dtype=np.int64) if record_times else None
        for i in range(n):
            t0 = perf_counter_ns() if record_times else 0
            res = self.decode_shot(dets[i])
            if record_times:
                times[i] = perf_counter_ns() - t0
            st = res.status
            if st == Status.OK_VALID:
                counts["ok"] += 1
                preds[i] = res.pred_obs
            elif st == Status.OK_LOW_CONFIDENCE:
                counts["low_conf"] += 1
                preds[i] = res.pred_obs
            elif st == Status.INVALID_SYNDROME:
                counts["invalid"] += 1
                preds[i] = 255  # sentinel: always counted as error
            elif st == Status.ABSTAINED:
                counts["abstained"] += 1
                preds[i] = 255
            elif st == Status.RESOURCE_CAPPED:
                counts["capped"] += 1
                preds[i] = 255
            else:
                counts["error"] += 1
                preds[i] = 255
        return preds, counts, times


class _BSDWrapper(BatchableDecoder):
    def __init__(self, inner, nl: int):
        self.inner = inner
        self.nl = nl

    def decode_shot(self, det_row: np.ndarray) -> DecodeResult:
        return self.inner.decode_shot(det_row)


class _SplitMWPM(BatchableDecoder):
    has_fast_batch = True

    def __init__(self, spec: CircuitSpec, *, correlated: bool = False):
        import pymatching

        self.nl = spec.circuit.num_observables
        self.correlated = correlated
        if correlated:
            self.pm = pymatching.Matching.from_detector_error_model(spec.dem_decomp, enable_correlations=True)
            self.primary = None
            self.l_off = np.zeros(self.nl, dtype=np.uint8)
        else:
            g = build_sector_graph(spec.circuit, spec.dem_full)
            self.primary = g.primary
            self.l_off = g.factors.l_off
            self.s_off = g.factors.s_off
            self.has_s_off = bool(np.any(self.s_off))
            # Exact split-Z priors (a-priori marginalized over opposite sector)
            split_p = g.p_base_z.copy()
            for u, bp in zip(g.bridge_z, g.bridge_p):
                ui = int(u)
                split_p[ui] = split_p[ui] * (1.0 - bp) + (1.0 - split_p[ui]) * bp
            dem_z = matrices_to_dem(g.zD, g.zL, np.clip(split_p, 1e-15, 0.499999))
            self.pm = pymatching.Matching.from_detector_error_model(dem_z)
        self.pm.ensure_num_fault_ids(self.nl)

    def decode_shot(self, det_row: np.ndarray) -> DecodeResult:
        if self.correlated:
            pred = np.asarray(self.pm.decode(det_row, enable_correlations=True), dtype=np.uint8)
        else:
            s = (det_row ^ self.s_off) if self.has_s_off else det_row
            pred = np.asarray(self.pm.decode(s[self.primary]), dtype=np.uint8) ^ self.l_off
        return DecodeResult(pred_obs=pred, status=Status.OK_VALID)

    def decode_batch(self, dets: np.ndarray, *, record_times: bool = False):
        if record_times:
            return super().decode_batch(dets, record_times=True)
        n = dets.shape[0]
        if self.correlated:
            preds = np.asarray(self.pm.decode_batch(dets, enable_correlations=True), dtype=np.uint8)
        else:
            s = (dets ^ self.s_off) if self.has_s_off else dets
            preds = np.asarray(self.pm.decode_batch(s[:, self.primary]), dtype=np.uint8) ^ self.l_off
        return preds, {"ok": n, "low_conf": 0, "invalid": 0, "abstained": 0, "capped": 0, "error": 0}, None


class _BeliefMatchingDecoder(BatchableDecoder):
    """Exact BeliefMatching (Higgott et al. 2023) using the shared Rust SIMD + sparse-cone BP engine + in-place PyMatching."""

    def __init__(self, spec: CircuitSpec, *, max_bp_iters: int = 20):
        import pymatching
        from scipy.sparse import csc_matrix
        from bsd._bsd import BeliefMatchingEngine
        from bsd.dem import bits as _bits

        self._bits = _bits
        self.nl = spec.circuit.num_observables
        n_checks = spec.dem_decomp.num_detectors

        # Merge duplicate decomposed hyperedges & graphlike edges identically to upstream `beliefmatching`
        hyperedge_ids: dict[tuple[int, ...], int] = {}
        hyperedge_dets_list: list[tuple[int, ...]] = []
        hyperedge_obs_list: list[tuple[int, ...]] = []
        priors_list: list[float] = []
        edge_ids: dict[tuple[int, ...], int] = {}
        edge_defs: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        edge_to_hypers: list[list[int]] = []
        seen_h2e: set[int] = set()

        for inst in spec.dem_decomp.flattened():
            if inst.type != "error":
                continue
            prob = float(inst.args_copy()[0])
            comp_dets: list[set[int]] = [set()]
            comp_obs: list[set[int]] = [set()]
            for t in inst.targets_copy():
                if t.is_separator():
                    comp_dets.append(set())
                    comp_obs.append(set())
                elif t.is_relative_detector_id():
                    comp_dets[-1].symmetric_difference_update((t.val,))
                elif t.is_logical_observable_id():
                    comp_obs[-1].symmetric_difference_update((t.val,))

            h_dets_set: set[int] = set()
            h_obs_set: set[int] = set()
            for ds, os_ in zip(comp_dets, comp_obs):
                h_dets_set.symmetric_difference_update(ds)
                h_obs_set.symmetric_difference_update(os_)
            h_dets = tuple(sorted(h_dets_set))
            h_obs = tuple(sorted(h_obs_set))
            if not h_dets and not h_obs:
                continue

            hid = hyperedge_ids.get(h_dets)
            if hid is None:
                hid = len(hyperedge_ids)
                hyperedge_ids[h_dets] = hid
                hyperedge_dets_list.append(h_dets)
                hyperedge_obs_list.append(h_obs)
                priors_list.append(0.0)
            else:
                hyperedge_obs_list[hid] = h_obs
            p_old = priors_list[hid]
            priors_list[hid] = p_old * (1.0 - prob) + prob * (1.0 - p_old)

            cur_eids: list[int] = []
            for ds, os_ in zip(comp_dets, comp_obs):
                d_tup = tuple(sorted(ds))
                l_tup = tuple(sorted(os_))
                if len(d_tup) > 2:
                    raise ValueError("BeliefMatching requires graphlike DEM components")
                if d_tup:
                    eid = edge_ids.get(d_tup)
                    if eid is None:
                        eid = len(edge_ids)
                        edge_ids[d_tup] = eid
                        edge_defs.append((d_tup, l_tup))
                        edge_to_hypers.append([])
                    else:
                        edge_defs[eid] = (d_tup, l_tup)
                    cur_eids.append(eid)

            if hid not in seen_h2e:
                seen_h2e.add(hid)
                for eid in sorted(set(cur_eids)):
                    edge_to_hypers[eid].append(hid)

        n_vars = len(priors_list)
        n_edges_pm = len(edge_defs)
        h2e_ptr = np.zeros(n_edges_pm + 1, dtype=np.int32)
        h2e_var_list: list[int] = []
        for eid, hlist in enumerate(edge_to_hypers):
            h2e_var_list.extend(sorted(hlist))
            h2e_ptr[eid + 1] = len(h2e_var_list)
        h2e_var = np.asarray(h2e_var_list, dtype=np.int32)

        var_obs_mask = np.zeros(n_vars, dtype=np.uint64)
        rows_list: list[int] = []
        cols_list: list[int] = []
        for hid, (h_dets, h_obs) in enumerate(zip(hyperedge_dets_list, hyperedge_obs_list)):
            m_obs = 0
            for r in h_obs:
                m_obs |= 1 << int(r)
            var_obs_mask[hid] = m_obs
            for d_id in h_dets:
                rows_list.append(d_id)
                cols_list.append(hid)

        D_csr = csc_matrix(
            (np.ones(len(rows_list), dtype=np.uint8), (rows_list, cols_list)),
            shape=(n_checks, n_vars),
        ).tocsr()
        self.engine = BeliefMatchingEngine(
            int(n_checks),
            int(n_vars),
            int(n_edges_pm),
            int(self.nl),
            D_csr.indptr.astype(np.int32),
            D_csr.indices.astype(np.int32),
            np.asarray(priors_list, dtype=np.float64),
            var_obs_mask,
            h2e_ptr,
            h2e_var,
            int(max_bp_iters),
        )

        # Persistent PyMatching graph matching upstream BeliefMatching (`use_virtual_boundary_node=True`)
        e_rows: list[int] = []
        e_cols: list[int] = []
        f_rows: list[int] = []
        f_cols: list[int] = []
        for eid, (d_tup, l_tup) in enumerate(edge_defs):
            for d_id in d_tup:
                e_rows.append(d_id)
                e_cols.append(eid)
            for l_id in l_tup:
                f_rows.append(l_id)
                f_cols.append(eid)
        edge_check_csc = csc_matrix(
            (np.ones(len(e_rows), dtype=np.uint8), (e_rows, e_cols)),
            shape=(n_checks, n_edges_pm),
        )
        edge_obs_csc = csc_matrix(
            (np.ones(len(f_rows), dtype=np.uint8), (f_rows, f_cols)),
            shape=(self.nl, n_edges_pm),
        )
        init_ps_e = np.clip(
            csc_matrix(
                (np.ones(len(h2e_var), dtype=np.float64), h2e_var, h2e_ptr),
                shape=(n_vars, n_edges_pm),
            ).T
            @ np.asarray(priors_list, dtype=np.float64),
            1e-14,
            1.0 - 1e-14,
        )
        self.pm = pymatching.Matching.from_check_matrix(
            edge_check_csc,
            weights=-np.log(init_ps_e),
            faults_matrix=edge_obs_csc,
            use_virtual_boundary_node=True,
        )
        self._edge_check_csc = edge_check_csc
        self._edge_obs_csc = edge_obs_csc
        self._ug = getattr(self.pm, "_matching_graph", None)
        self._has_fast_weights = hasattr(self._ug, "set_edge_weights_by_index")
        if self._has_fast_weights:
            _ = self.pm.decode(np.zeros(n_checks, dtype=np.uint8))
        self._all_idx = np.arange(n_edges_pm, dtype=np.int64)
        self._w_buf = np.empty(n_edges_pm, dtype=np.float64)

    def decode_shot(self, det_row: np.ndarray) -> DecodeResult:
        s = np.ascontiguousarray(det_row, dtype=np.uint8)
        t0 = perf_counter_ns()
        conv, obs_mask, _ = self.engine.decode_bp_into(s, self._w_buf)
        t1 = perf_counter_ns()
        if conv:
            pred = self._bits(int(obs_mask), self.nl)
            return DecodeResult(
                pred_obs=pred,
                status=Status.OK_VALID,
                diagnostic={"condition_ns": t1 - t0, "backend_ns": 0},
            )
        if self._has_fast_weights:
            self._ug.set_edge_weights_by_index(self._all_idx, self._w_buf)
            pred = np.asarray(self.pm.decode(s), dtype=np.uint8)
        else:
            import pymatching

            pm = pymatching.Matching.from_check_matrix(
                self._edge_check_csc,
                weights=self._w_buf,
                faults_matrix=self._edge_obs_csc,
                use_virtual_boundary_node=True,
            )
            pred = np.asarray(pm.decode(s), dtype=np.uint8)
        t2 = perf_counter_ns()
        return DecodeResult(
            pred_obs=pred,
            status=Status.OK_VALID,
            diagnostic={"condition_ns": t1 - t0, "backend_ns": t2 - t1},
        )


class _SplitChromobius(BatchableDecoder):
    has_fast_batch = True

    def __init__(self, spec: CircuitSpec):
        import chromobius

        self.nl = spec.circuit.num_observables
        # Remap 5-coord color_code_stim or pass through native 4-coord Chromobius annotations
        dem_hdr = stim.DetectorErrorModel()
        for inst in spec.dem_xz.flattened():
            if inst.type == "detector":
                args = inst.args_copy()
                if len(args) == 4:
                    dem_hdr.append("detector", args, inst.targets_copy())
                else:
                    x, y, t, basis, color, *extra = args
                    dem_hdr.append(
                        "detector", [x, y, t, color + (3 if basis == 2 else 0), *extra], inst.targets_copy()
                    )
            else:
                dem_hdr.append(inst)
        self.dec = chromobius.compile_decoder_for_dem(dem_hdr)
        self.nd = spec.circuit.num_detectors
        g = build_sector_graph(spec.circuit, spec.dem_full)
        self.primary = g.primary

    def decode_shot(self, det_row: np.ndarray) -> DecodeResult:
        s_full = np.zeros(self.nd, dtype=np.uint8)
        s_full[self.primary] = det_row[self.primary]
        out = self.dec.predict_obs_flips_from_dets_bit_packed(np.packbits(s_full, bitorder="little"))
        pred = np.unpackbits(out, count=self.nl, bitorder="little")
        return DecodeResult(pred_obs=pred, status=Status.OK_VALID)

    def decode_batch(self, dets: np.ndarray, *, record_times: bool = False):
        if record_times:
            return super().decode_batch(dets, record_times=True)
        n = dets.shape[0]
        s_full = np.zeros((n, self.nd), dtype=np.uint8)
        s_full[:, self.primary] = dets[:, self.primary]
        packed = np.packbits(s_full, axis=1, bitorder="little")
        out = self.dec.predict_obs_flips_from_dets_bit_packed(packed)
        preds = np.unpackbits(out, axis=1, count=self.nl, bitorder="little")
        return preds, {"ok": n, "low_conf": 0, "invalid": 0, "abstained": 0, "capped": 0, "error": 0}, None


class _StaticTesseract(BatchableDecoder):
    """Split-Z or Full-XZ upstream Tesseract-Def decoder."""

    def __init__(self, spec: CircuitSpec, *, full: bool):
        from tesseract_decoder import tesseract as t_mod, utils as t_utils

        self.nl = spec.circuit.num_observables
        self.full = full
        if full:
            D, L, p = dem_to_canonical_matrices(spec.dem_full)
            f = preprocess_dem_factors(D, L, p)
            self.primary = None
            self.D_csr = f.D.tocsr()
            self.L_csr = f.L.tocsr()
            self.s_off = f.s_off
            self.l_off = f.l_off
            dem_t = matrices_to_dem(f.D, f.L, np.clip(f.p, 1e-12, 0.499999))
        else:
            g = build_sector_graph(spec.circuit, spec.dem_full)
            self.primary = g.primary
            self.D_csr = g.zD.tocsr()
            self.L_csr = g.zL.tocsr()
            self.s_off = g.factors.s_off
            self.l_off = g.factors.l_off
            split_p = g.p_base_z.copy()
            for u, bp in zip(g.bridge_z, g.bridge_p):
                ui = int(u)
                split_p[ui] = split_p[ui] * (1.0 - bp) + (1.0 - split_p[ui]) * bp
            dem_t = matrices_to_dem(g.zD, g.zL, np.clip(split_p, 1e-12, 0.499999))
        self.has_s_off = bool(np.any(self.s_off))
        self.n_cols = self.D_csr.shape[1]
        self.dec = t_mod.TesseractConfig(
            dem=dem_t, det_order_method=t_utils.Index, **TESSERACT_CFG
        ).compile_decoder()

    def decode_shot(self, det_row: np.ndarray) -> DecodeResult:
        s = (det_row ^ self.s_off) if self.has_s_off else det_row
        if self.primary is not None:
            s = s[self.primary]
        if not np.any(s):
            return DecodeResult(pred_obs=self.l_off.copy(), status=Status.OK_VALID)
        self.dec.decode(s)
        idx = self.dec.predicted_errors_buffer
        low = bool(self.dec.low_confidence_flag)
        if not len(idx):
            return DecodeResult(status=Status.RESOURCE_CAPPED)
        ehat = np.zeros(self.n_cols, dtype=np.uint8)
        np.bitwise_xor.at(ehat, np.asarray(idx, dtype=np.intp), 1)
        if not np.array_equal(np.asarray((self.D_csr @ ehat) % 2, dtype=np.uint8).ravel(), s):
            return DecodeResult(status=Status.INVALID_SYNDROME)
        pred = np.asarray((self.L_csr @ ehat) % 2, dtype=np.uint8).ravel() ^ self.l_off
        return DecodeResult(pred_obs=pred, status=Status.OK_LOW_CONFIDENCE if low else Status.OK_VALID)


class _StaticRelayBP(BatchableDecoder):
    """Split-Z or Full-XZ upstream Relay-BP-300 decoder."""

    def __init__(self, spec: CircuitSpec, *, full: bool):
        import relay_bp

        self.nl = spec.circuit.num_observables
        self.full = full
        if full:
            D, L, p = dem_to_canonical_matrices(spec.dem_full)
            f = preprocess_dem_factors(D, L, p)
            self.primary = None
            self.D_csr = f.D.tocsr()
            self.L_csr = f.L.tocsr()
            self.s_off = f.s_off
            self.l_off = f.l_off
            priors = np.clip(f.p, 1e-12, 0.499999)
        else:
            g = build_sector_graph(spec.circuit, spec.dem_full)
            self.primary = g.primary
            self.D_csr = g.zD.tocsr()
            self.L_csr = g.zL.tocsr()
            self.s_off = g.factors.s_off
            self.l_off = g.factors.l_off
            split_p = g.p_base_z.copy()
            for u, bp in zip(g.bridge_z, g.bridge_p):
                ui = int(u)
                split_p[ui] = split_p[ui] * (1.0 - bp) + (1.0 - split_p[ui]) * bp
            priors = np.clip(split_p, 1e-12, 0.499999)
        self.has_s_off = bool(np.any(self.s_off))
        self.dec = relay_bp.RelayDecoderF32(
            self.D_csr, np.ascontiguousarray(priors, dtype=np.float64), **relay_cfg_for(spec.key)
        )

    def decode_shot(self, det_row: np.ndarray) -> DecodeResult:
        s = (det_row ^ self.s_off) if self.has_s_off else det_row
        if self.primary is not None:
            s = s[self.primary]
        if not np.any(s):
            return DecodeResult(pred_obs=self.l_off.copy(), status=Status.OK_VALID)
        res = self.dec.decode_detailed(s)
        ehat = np.asarray(res.decoding, dtype=np.uint8)
        if (not res.success) or not np.array_equal(
            np.asarray((self.D_csr @ ehat) % 2, dtype=np.uint8).ravel(), s
        ):
            return DecodeResult(status=Status.INVALID_SYNDROME)
        pred = np.asarray((self.L_csr @ ehat) % 2, dtype=np.uint8).ravel() ^ self.l_off
        return DecodeResult(pred_obs=pred, status=Status.OK_VALID)


class _StaticLDPC(BatchableDecoder):
    """BP+OSD with order-10 combination sweep."""

    def __init__(self, spec: CircuitSpec, *, full: bool = False, max_iter: int = 30, order: int = 4):
        import ldpc

        self.nl = spec.circuit.num_observables
        self.full = full
        if full:
            D, L, p = dem_to_canonical_matrices(spec.dem_full)
            f = preprocess_dem_factors(D, L, p)
            self.primary = None
            D_csc = f.D.tocsc()
            self.D_csr = f.D.tocsr()
            self.L_csr = f.L.tocsr()
            self.s_off = f.s_off
            self.l_off = f.l_off
            p_c = np.clip(f.p, 1e-12, 0.499999).tolist()
        else:
            g = build_sector_graph(spec.circuit, spec.dem_full)
            self.primary = g.primary
            D_csc = g.zD.tocsc()
            self.D_csr = g.zD.tocsr()
            self.L_csr = g.zL.tocsr()
            self.s_off = g.factors.s_off
            self.l_off = g.factors.l_off
            split_p = g.p_base_z.copy()
            for u, bp in zip(g.bridge_z, g.bridge_p):
                ui = int(u)
                split_p[ui] = split_p[ui] * (1.0 - bp) + (1.0 - split_p[ui]) * bp
            p_c = np.clip(split_p, 1e-12, 0.499999).tolist()
        self.has_s_off = bool(np.any(self.s_off))
        self.dec = ldpc.BpOsdDecoder(
            D_csc,
            error_channel=p_c,
            max_iter=int(max_iter),
            bp_method="product_sum",
            osd_method="osd_cs" if order > 0 else "osd_0",
            osd_order=int(order),
            omp_thread_count=1,
        )

    def decode_shot(self, det_row: np.ndarray) -> DecodeResult:
        s = (det_row ^ self.s_off) if self.has_s_off else det_row
        sz = s if self.primary is None else s[self.primary]
        if not np.any(sz):
            return DecodeResult(pred_obs=self.l_off.copy(), status=Status.OK_VALID)
        ehat = np.asarray(self.dec.decode(sz), dtype=np.uint8)
        if not np.array_equal(np.asarray((self.D_csr @ ehat) % 2, dtype=np.uint8).ravel(), sz):
            return DecodeResult(status=Status.INVALID_SYNDROME)
        pred = np.asarray((self.L_csr @ ehat) % 2, dtype=np.uint8).ravel() ^ self.l_off
        return DecodeResult(pred_obs=pred, status=Status.OK_VALID)


class _BlindErasureDecoder(BatchableDecoder):
    def __init__(self, spec: CircuitSpec):
        import pymatching

        self.nl = spec.circuit.num_observables
        self.syndrome_rows = np.asarray(spec.syndrome_rows, dtype=np.intp)
        self.pm = pymatching.Matching.from_detector_error_model(spec.blind_dem)
        self.pm.ensure_num_fault_ids(self.nl)
        self.has_fast_batch = True

    def decode_shot(self, det_row: np.ndarray) -> DecodeResult:
        s = det_row[self.syndrome_rows]
        return DecodeResult(pred_obs=np.asarray(self.pm.decode(s), dtype=np.uint8), status=Status.OK_VALID)

    def decode_batch(self, dets: np.ndarray, *, record_times: bool = False):
        if record_times:
            return super().decode_batch(dets, record_times=record_times)
        n = dets.shape[0]
        preds = np.asarray(self.pm.decode_batch(dets[:, self.syndrome_rows]), dtype=np.uint8)
        return preds, {"ok": n, "low_conf": 0, "invalid": 0, "abstained": 0, "capped": 0, "error": 0}, None


class _InPlaceSplitErasureMWPM(BatchableDecoder):
    """Exact persistent-graph Split-Erasure MWPM on the primary Z-sector graph (no opposite-sector conditioning)."""

    def __init__(self, spec: CircuitSpec):
        import pymatching
        from bsd.dem import classify_css_sectors, xor_prob

        self.nl = spec.circuit.num_observables
        self.channel = extract_erasure_channel(spec.circuit)
        self.flags = np.asarray(self.channel.flags, dtype=np.intp)
        self.syndrome_rows = np.asarray(self.channel.syndrome_rows, dtype=np.intp)
        res_dem = self.channel.residual_circuit.detector_error_model(
            approximate_disjoint_errors=True, ignore_decomposition_failures=True
        )
        p_full, o_full, _ = classify_css_sectors(spec.circuit)
        row_pos = {int(r): idx for idx, r in enumerate(self.channel.syndrome_rows)}
        primary = [row_pos[int(d)] for d in p_full]
        self.primary = np.asarray(primary, dtype=np.intp)
        self.n_z = len(primary)

        D, L, p = dem_to_canonical_matrices(res_dem)
        f = preprocess_dem_factors(D, L, p)
        self.factors = f

        zx = {int(d): i for i, d in enumerate(primary)}
        supports = matrix_supports(f.D)
        logicals = matrix_supports(f.L)

        z_labels: list[tuple[int, int]] = []
        z_at: dict[tuple[int, int], int] = {}
        split_p: list[float] = []

        def z_col(zm: int, lm: int) -> int:
            k = (zm, lm)
            if k not in z_at:
                z_at[k] = len(z_labels)
                z_labels.append(k)
                split_p.append(0.0)
            return z_at[k]

        for ds, ls, prob in zip(supports, logicals, f.p):
            zm = mask(zx[d] for d in ds if d in zx)
            lm = mask(ls)
            if zm or lm:
                u = z_col(zm, lm)
                split_p[u] = xor_prob(split_p[u], float(prob))

        prim_set = set(zx.keys())
        site_z: list[int] = []
        site_pz: list[float] = []
        for outcomes in self.channel.choices:
            proj: dict[tuple[int, int], float] = {}
            nz_z: set[tuple[int, int]] = set()
            for dm, lm, prob in outcomes:
                ds_o = supp_tuple(dm)
                zp = mask(zx[d] for d in ds_o if d in prim_set)
                proj[(zp, lm)] = proj.get((zp, lm), 0.0) + float(prob)
                if zp:
                    nz_z.add((zp, lm))
            z_key = next(iter(nz_z)) if nz_z else None
            u_idx = z_col(*z_key) if z_key is not None else -1
            pz = proj.get(z_key, 0.0) if z_key is not None else 0.0
            site_z.append(u_idx)
            site_pz.append(pz)

        self.site_z = np.asarray(site_z, dtype=np.int32)
        self.site_pz = np.asarray(site_pz, dtype=np.float64)
        self.split_p = np.asarray(split_p, dtype=np.float64)
        self.pm = pymatching.Matching()
        self.edges_meta = []
        for (dm, lm), prob in zip(z_labels, self.split_p):
            rows = supp_tuple(dm)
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
        self._base_w = np.array([e[3] for e in self.edges_meta], dtype=np.float64)
        self._ug = getattr(self.pm, "_matching_graph", None)
        self._has_fast = hasattr(self._ug, "set_edge_weights_by_index")
        if self._has_fast:
            _ = self.pm.decode(np.zeros(self.n_z, dtype=np.uint8))

    def decode_shot(self, det_row: np.ndarray) -> DecodeResult:
        s_res = det_row[self.syndrome_rows] ^ self.factors.s_off
        sz = s_res[self.primary]
        if not np.any(sz):
            return DecodeResult(pred_obs=self.factors.l_off.copy(), status=Status.OK_VALID)
        fired = np.flatnonzero(det_row[self.flags])
        mod_map: dict[int, float] = {}
        for h in fired.tolist():
            u = int(self.site_z[h])
            if u < 0:
                continue
            pz = float(self.site_pz[h])
            if abs(pz - 0.5) < 1e-12:
                mod_map[u] = 0.5
            else:
                cur = mod_map.get(u, float(self.split_p[u]))
                mod_map[u] = cur * (1.0 - pz) + (1.0 - cur) * pz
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
                    self._ug.set_edge_weights_by_index(idx_arr, self._base_w[idx_arr])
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
                        a, b, fids, w0 = self.edges_meta[j]
                        if b is None:
                            self.pm.add_boundary_edge(a, fault_ids=fids, weight=w0, merge_strategy="replace")
                        else:
                            self.pm.add_edge(a, b, fault_ids=fids, weight=w0, merge_strategy="replace")
        else:
            pred = np.asarray(self.pm.decode(sz), dtype=np.uint8) ^ self.factors.l_off
        return DecodeResult(pred_obs=pred, status=Status.OK_VALID)


def make_decoder(spec: CircuitSpec, decoder_key: str):
    """Construct a decoder with the parameters used in the paper."""
    beta = DEFAULT_BETA[spec.family]
    iters = DEFAULT_T
    nl = spec.circuit.num_observables
    if decoder_key == "mwpm":
        return _SplitMWPM(spec, correlated=False)
    if decoder_key == "corr_mwpm":
        return _SplitMWPM(spec, correlated=True)
    if decoder_key == "belief_matching":
        return _BeliefMatchingDecoder(spec)
    if decoder_key == "bsd_mwpm":
        return _BSDWrapper(BSDMWPM(spec.circuit, spec.dem_full, beta_cal=beta, iterations=iters), nl)
    if decoder_key == "chromobius":
        return _SplitChromobius(spec)
    if decoder_key == "bsd_chromobius":
        return _BSDWrapper(
            BSDChromobius(spec.circuit, spec.dem_full, dem_xz=spec.dem_xz, beta_cal=beta, iterations=iters),
            nl,
        )
    if decoder_key == "split_tesseract":
        return _StaticTesseract(spec, full=False)
    if decoder_key == "full_tesseract":
        return _StaticTesseract(spec, full=True)
    if decoder_key == "bsd_tesseract":
        return _BSDWrapper(
            BSDTesseract(spec.circuit, spec.dem_full, beta_cal=beta, iterations=iters, **BSD_TESSERACT_CFG),
            nl,
        )
    if decoder_key == "split_relay":
        return _StaticRelayBP(spec, full=False)
    if decoder_key == "full_relay":
        return _StaticRelayBP(spec, full=True)
    if decoder_key == "bsd_relay":
        return _BSDWrapper(
            BSDRelayBP(
                spec.circuit, spec.dem_full, beta_cal=beta, iterations=iters, **relay_cfg_for(spec.key)
            ),
            nl,
        )
    if decoder_key == "split_bposd":
        return _StaticLDPC(spec, full=False, max_iter=BPOSD_CFG["max_iter"], order=BPOSD_CFG["order"])
    if decoder_key == "bsd_bposd":
        return _BSDWrapper(
            BSDBPOSD(
                spec.circuit,
                spec.dem_full,
                beta_cal=beta,
                iterations=iters,
                max_iter=BPOSD_CFG["max_iter"],
                osd_order=BPOSD_CFG["order"],
            ),
            nl,
        )
    if decoder_key == "blind_mwpm":
        return _BlindErasureDecoder(spec)
    if decoder_key == "split_e_mwpm":
        return _InPlaceSplitErasureMWPM(spec)
    if decoder_key == "bsd_e_mwpm":
        return _BSDWrapper(BSDErasureMWPM(spec.circuit), nl)
    if decoder_key == "bsd_2p_tesseract":
        return _BSDWrapper(BSDTesseract(spec.circuit, spec.dem_full, two_pass=True, **BSD_TESSERACT_CFG), nl)
    raise ValueError(f"Unknown decoder {decoder_key!r}")
