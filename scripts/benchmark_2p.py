"""Paired color-code experiment for Figure 6, sampling the full detector error model."""

import argparse
import json
import time
from benchmark import build_circuit_spec, make_decoder
from decoders import BSD_TESSERACT_CFG
from bsd import BSDTesseract, BSD2PDecoder, Status
import numpy as np


def sample(sampler, shots):
    for first in range(0, shots, 512):
        dets, obs, _ = sampler.sample(min(512, shots - first), return_errors=False)
        yield from zip(dets.astype(np.uint8), obs.astype(np.uint8))


def _status_key(st: Status) -> str:
    if st == Status.OK_VALID:
        return "ok"
    if st == Status.OK_LOW_CONFIDENCE:
        return "low_conf"
    if st == Status.INVALID_SYNDROME:
        return "invalid"
    if st == Status.ABSTAINED:
        return "abstained"
    if st == Status.RESOURCE_CAPPED:
        return "capped"
    return "error"


def run(d: int, p: float, shots: int, seed: int, anatomy: bool):
    start = time.perf_counter()
    spec = build_circuit_spec(f"color_d{d}", p)
    bsd_2p = BSDTesseract(
        spec.circuit, spec.dem_full, beta_cal=1.0, iterations=10, two_pass=True, **BSD_TESSERACT_CFG
    )
    rec: BSD2PDecoder = bsd_2p.decode_shot.__self__
    if anatomy:
        full = make_decoder(spec, "full_tesseract")
        # Larger beam for diagnosing primary search failures.
        hi_cfg = dict(det_beam=30, pqlimit=600_000, beam_climbing=True, num_det_orders=16, seed=2384753)
        hi_bsd = BSDTesseract(
            spec.circuit, spec.dem_full, beta_cal=1.0, iterations=10, two_pass=True, **hi_cfg
        )
        larger_beam = hi_bsd.decode_shot.__self__
    cond = rec.conditioner
    g = rec.graph
    quiet = cond.quiet_priors

    sampler = spec.dem_full.compile_sampler(seed=seed)
    arms = ["bsd", "bsd_2p"]
    errors = {a: 0 for a in arms}
    status = {
        a: {"ok": 0, "low_conf": 0, "invalid": 0, "abstained": 0, "capped": 0, "error": 0} for a in arms
    }
    solves = {a: 0 for a in arms}
    paired_2p = {"both_ok": 0, "rescues": 0, "regressions": 0, "both_fail": 0}

    anat_counts = {
        "bsd_fails": 0,
        "prim_mle_rescued": 0,
        "full_rescued_corr_lim": 0,
        "full_also_failed": 0,
        "full_capped_on_bsd_fail": 0,
        "corr_lim_x_conflicted": 0,
        "corr_lim_fixed_by_bsd2p": 0,
    }
    triggered_shots = 0
    arb_shots = 0

    for row, truth in sample(sampler, shots):
        s_full = cond._preprocess_full_syndrome(row)
        has_conf = False
        if s_full is None:
            res_bsd = BSDTesseract.decode_shot(bsd_2p, row)  # abstained
            res_2p = res_bsd
            n_2p = 0
        else:
            sz = s_full[g.primary]
            sx = s_full[g.opposite]
            if not sz.any() or not sx.any():
                res_bsd = rec.unary_decode(row)
                res_2p = res_bsd
                n_2p = 1
            else:
                p1 = np.empty_like(quiet)
                cond._engine.condition_into(sx, p1, True)
                res_bsd, cols1_raw = rec.solve(sz, p1)
                cols1 = [int(u) for u in cols1_raw] if cols1_raw is not None else None
                has_conf = (cols1 is None) or rec._has_x_conflict(cols1, p1)
                if not has_conf:
                    res_2p = res_bsd
                    n_2p = 1
                else:
                    triggered_shots += 1
                    n_2p = 2
                    p_t10 = cond.reciprocal_engine.propose_turbo(sx, sz, p1)
                    try:
                        alt_2p, cols_2p = rec.solve(sz, p_t10)
                    except (RuntimeError, ValueError):
                        alt_2p, cols_2p = None, None
                    if cols_2p is None:
                        res_2p = res_bsd
                    elif cols1 is None:
                        res_2p = alt_2p
                    elif np.array_equal(alt_2p.pred_obs, res_bsd.pred_obs):
                        res_2p = res_bsd
                    else:
                        arb_shots += 1
                        res_2p = rec.arbitrate(sx, res_bsd, alt_2p, cols1, [int(u) for u in cols_2p])

        # Record BSD & BSD-2P
        st_b = _status_key(res_bsd.status)
        st_2 = _status_key(res_2p.status)
        status["bsd"][st_b] += 1
        status["bsd_2p"][st_2] += 1
        solves["bsd"] += 1
        solves["bsd_2p"] += n_2p

        fail_b = (
            st_b not in ("ok", "low_conf")
            or res_bsd.pred_obs is None
            or not np.array_equal(res_bsd.pred_obs, truth)
        )
        fail_2 = (
            st_2 not in ("ok", "low_conf")
            or res_2p.pred_obs is None
            or not np.array_equal(res_2p.pred_obs, truth)
        )
        if fail_b:
            errors["bsd"] += 1
        if fail_2:
            errors["bsd_2p"] += 1

        if (not fail_b) and (not fail_2):
            paired_2p["both_ok"] += 1
        elif fail_b and (not fail_2):
            paired_2p["rescues"] += 1
        elif (not fail_b) and fail_2:
            paired_2p["regressions"] += 1
        else:
            paired_2p["both_fail"] += 1

        if anatomy and fail_b:
            anat_counts["bsd_fails"] += 1
            # Check the larger beam on the same primary priors.
            if s_full is not None and sz.any() and sx.any():
                r_hi, _ = larger_beam.solve(sz, p1)
                if r_hi.pred_obs is not None and np.array_equal(r_hi.pred_obs, truth):
                    anat_counts["prim_mle_rescued"] += 1
            # Check the full joint detector error model.
            rf = full.decode_shot(row)
            if rf.status == Status.RESOURCE_CAPPED or rf.pred_obs is None:
                anat_counts["full_capped_on_bsd_fail"] += 1
                anat_counts["full_also_failed"] += 1
            elif np.array_equal(rf.pred_obs, truth):
                anat_counts["full_rescued_corr_lim"] += 1
                if has_conf:
                    anat_counts["corr_lim_x_conflicted"] += 1
                if not fail_2:
                    anat_counts["corr_lim_fixed_by_bsd2p"] += 1
            else:
                anat_counts["full_also_failed"] += 1

    rec_out = {
        "d": d,
        "rounds": d,
        "p": p,
        "shots": shots,
        "seed": seed,
        "anatomy": anatomy,
        "triggered_shots": triggered_shots,
        "arb_shots": arb_shots,
        "errors": errors,
        "status": status,
        "solves": solves,
        "paired_2p": paired_2p,
        "anatomy_counts": anat_counts if anatomy else None,
        "wall_s": time.perf_counter() - start,
    }
    return rec_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distance", type=int, default=5)
    parser.add_argument("--p", type=float, default=0.002)
    parser.add_argument("--shots", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--anatomy",
        action="store_true",
        help="classify BSD failures with larger-beam and full-model searches",
    )
    args = parser.parse_args()
    if args.shots < 1 or args.seed < 0:
        parser.error("shots must be positive and seed must be nonnegative")
    print(json.dumps(run(args.distance, args.p, args.shots, args.seed, args.anatomy)))
