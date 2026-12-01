"""Local Monte Carlo accuracy and warm per-shot runtime measurements."""

import argparse
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

for variable in (
    "RAYON_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[variable] = "1"

import numpy as np
import sinter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from circuits import build_circuit_spec
from decoders import make_decoder

SMOKE = [
    ("surface_d3", 0.005, None, "bsd_mwpm"),
    ("surface_d3", 0.005, None, "belief_matching"),
    ("color_d3", 0.003, None, "bsd_chromobius"),
    ("color_d3", 0.003, None, "bsd_tesseract"),
    ("bb72", 0.002, None, "bsd_relay"),
    ("bb72", 0.002, None, "bsd_bposd"),
    ("corr_erasure_d3", 0.02, 0.98, "bsd_e_mwpm"),
    ("color_d3", 0.003, None, "bsd_2p_tesseract"),
]


def measure(key, p, r_e, decoder_key, shots, seed, timing=True):
    start = perf_counter_ns()
    spec = build_circuit_spec(key, p, r_e=r_e)
    decoder = make_decoder(spec, decoder_key)
    setup_ms = (perf_counter_ns() - start) / 1e6
    sampler = spec.circuit.compile_detector_sampler(seed=seed)
    for row in sampler.sample(min(20, max(5, shots // 20))).astype(np.uint8):
        decoder.decode_shot(row)
    errors = 0
    status = {}
    runtimes = np.empty(shots, dtype=np.float64) if timing else None
    for first in range(0, shots, 512):
        batch = min(512, shots - first)
        dets, obs = sampler.sample(batch, separate_observables=True)
        predictions, counts, times = decoder.decode_batch(dets.astype(np.uint8), record_times=timing)
        if timing:
            runtimes[first : first + batch] = times / 1e3
        errors += int(np.count_nonzero(np.any(predictions != obs, axis=1)))
        for name, count in counts.items():
            status[name] = status.get(name, 0) + count
    fit = sinter.fit_binomial(num_hits=errors, num_shots=shots, max_likelihood_factor=1000)
    return dict(
        circuit=key,
        p=p,
        r_e=r_e,
        rounds=spec.rounds,
        decoder=decoder_key,
        shots=shots,
        seed=seed,
        status=status,
        errors=errors,
        timeouts=0,
        logical_error_rate_per_round={
            name: 1 - (1 - getattr(fit, name)) ** (1 / spec.rounds) for name in ("low", "best", "high")
        },
        platform=platform.system(),
        architecture=platform.machine(),
        setup_ms=setup_ms,
        runtime_us={f"p{q}": float(np.percentile(runtimes, q)) for q in (50, 95, 99)} if timing else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--paper-grid",
        choices=["accuracy", "runtime"],
        help="repeat all saved cells at their original shot counts, or use --shots to set a smaller budget per cell",
    )
    modes.add_argument(
        "--smoke",
        action="store_true",
        help="run all five primary decoders, BeliefMatching, BSD-Erasure and BSD-2P",
    )
    parser.add_argument(
        "--circuit",
        default="surface_d3",
        help="surface_dN, color_dN, bb72/144/288, erasure_dN or corr_erasure_dN",
    )
    parser.add_argument(
        "--decoder", default="bsd_mwpm", help="decoder_key in data/merged_stats.json or bsd_2p_tesseract"
    )
    parser.add_argument("--p", type=float, default=0.005)
    parser.add_argument("--r-e", type=float, help="erasure conversion fraction")
    parser.add_argument(
        "--shots", type=int, help="sample size per cell, default 16 unless repeating the paper grid"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if (args.shots is not None and args.shots < 1) or args.seed < 0:
        parser.error("shots must be positive and seed must be nonnegative")
    if args.paper_grid:
        root = Path(__file__).resolve().parents[1]
        with (root / "data" / "merged_stats.json").open() as stream:
            records = json.load(stream)[args.paper_grid]
        for cell, record in records.items():
            result = measure(
                record["circuit_key"],
                record["p"],
                record.get("r_e"),
                record["decoder_key"],
                args.shots or record["shots"],
                args.seed,
                timing=args.paper_grid == "runtime",
            )
            print(json.dumps({"cell": cell, **result}), flush=True)
        return
    cells = SMOKE if args.smoke else [(args.circuit, args.p, args.r_e, args.decoder)]
    for cell in cells:
        result = measure(*cell, args.shots or 16, args.seed)
        print(json.dumps(result), flush=True)
        if args.smoke and result["status"]["ok"] + result["status"]["low_conf"] == 0:
            raise RuntimeError(f"No valid predictions from {cell[-1]}")


if __name__ == "__main__":
    main()
