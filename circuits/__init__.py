"""Load paper circuits and generate uniform-noise circuits at additional error rates."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import stim

from bsd.dem import build_sector_graph
from .erasure import generate_erasure


BENCHMARK_DIR = Path(__file__).resolve().parent

BB_DISTANCES = {"bb72": 6, "bb144": 12, "bb288": 18}


@lru_cache(maxsize=1)
def _load_manifest() -> dict:
    return json.loads((BENCHMARK_DIR / "manifest.json").read_text(encoding="utf-8"))


def _p_tag(p: float) -> str:
    return f"{float(p):g}"


@dataclass
class CircuitSpec:
    key: str
    family: str  # "surface" | "color" | "bb" | "erasure"
    distance: int
    rounds: int
    p: float
    circuit: stim.Circuit
    dem_full: stim.DetectorErrorModel
    dem_decomp: stim.DetectorErrorModel | None = None
    dem_xz: stim.DetectorErrorModel | None = None
    blind_circuit: stim.Circuit | None = None
    blind_dem: stim.DetectorErrorModel | None = None
    flags: tuple[int, ...] = ()
    syndrome_rows: tuple[int, ...] = ()
    erasure_fraction: float | None = None


def build_surface_uniform(d: int, p: float) -> CircuitSpec:
    """Standard Stim rotated surface code Z-memory (r = d) under uniform depolarizing noise p."""
    manifest = _load_manifest()
    mkey = f"surface_d{d}_p{_p_tag(p)}"
    if manifest["surface"].get(mkey, {}).get("p") == p:
        c = stim.Circuit.from_file(BENCHMARK_DIR / manifest["surface"][mkey]["path"])
    else:
        c = stim.Circuit.generated(
            "surface_code:rotated_memory_z",
            distance=d,
            rounds=d,
            after_clifford_depolarization=float(p),
            after_reset_flip_probability=float(p),
            before_measure_flip_probability=float(p),
            before_round_data_depolarization=float(p),
        )
    dem_full = c.detector_error_model(ignore_decomposition_failures=True)
    dem_decomp = c.detector_error_model(decompose_errors=True)
    return CircuitSpec(
        key=f"surface_d{d}",
        family="surface",
        distance=d,
        rounds=d,
        p=float(p),
        circuit=c,
        dem_full=dem_full,
        dem_decomp=dem_decomp,
    )


def _build_color_dem_xz(circuit: stim.Circuit, dem_full: stim.DetectorErrorModel) -> stim.DetectorErrorModel:
    """Project the DEM onto the primary sector and retain detector coordinates."""
    g = build_sector_graph(circuit, dem_full)
    coords = circuit.get_detector_coordinates()
    prim = g.primary
    dem_xz = stim.DetectorErrorModel()
    for d_id, crd in sorted(coords.items()):
        dem_xz.append("detector", crd, [stim.target_relative_detector_id(d_id)])
    split_p = g.p_base_z.copy()
    for u, bp in zip(g.bridge_z, g.bridge_p):
        ui = int(u)
        split_p[ui] = split_p[ui] * (1.0 - bp) + (1.0 - split_p[ui]) * bp
    for rows, lm, prob in zip(g.z_supps, g.z_ls, split_p):
        targs = [stim.target_relative_detector_id(int(prim[r])) for r in rows]
        for b in range(g.nl):
            if (lm >> b) & 1:
                targs.append(stim.target_logical_observable_id(b))
        dem_xz.append("error", float(np.clip(prob, 1e-15, 0.499999)), targs)
    return dem_xz


def generate_uniform(family: str, code_key: str, p: float) -> stim.Circuit:
    """Reuse a shipped extraction schedule and replace its uniform error rate."""
    template = next((r for r in _load_manifest()[family].values()
                     if r["circuit_key"] == code_key), None)
    if template is None:
        raise KeyError(f"No circuit schedule for {code_key}")
    def scale(circuit):
        result = stim.Circuit()
        for inst in circuit:
            if isinstance(inst, stim.CircuitRepeatBlock):
                result += scale(inst.body_copy()) * inst.repeat_count
            elif stim.gate_data(inst.name).is_noisy_gate and inst.gate_args_copy():
                if inst.gate_args_copy() != [template["p"]]:
                    raise ValueError(f"Expected uniform noise in {template['path']}")
                result.append(inst.name, inst.targets_copy(), p)
            else:
                result.append(inst)
        return result
    return scale(stim.Circuit.from_file(BENCHMARK_DIR / template["path"]))


def build_color_uniform(d: int, p: float) -> CircuitSpec:
    """Superdense 2D triangular color code Z-memory (r = d) under uniform depolarizing noise p."""
    manifest = _load_manifest()
    mkey = f"color_d{d}_p{_p_tag(p)}"
    if manifest["color"].get(mkey, {}).get("p") == p:
        c = stim.Circuit.from_file(BENCHMARK_DIR / manifest["color"][mkey]["path"])
    else:
        c = generate_uniform("color", f"color_d{d}", p)
    dem_full = c.detector_error_model(ignore_decomposition_failures=True)
    dem_xz = _build_color_dem_xz(c, dem_full)
    return CircuitSpec(
        key=f"color_d{d}",
        family="color",
        distance=d,
        rounds=d,
        p=float(p),
        circuit=c,
        dem_full=dem_full,
        dem_xz=dem_xz,
    )


def build_bb_uniform(code_key: str, p: float) -> CircuitSpec:
    """Standard Bravyi/Gong depth-7 CX bivariate bicycle Z-memory (r = d) under uniform depolarizing noise p."""
    distance = BB_DISTANCES[code_key]
    manifest = _load_manifest()
    mkey = f"{code_key}_p{_p_tag(p)}"
    if manifest["bb"].get(mkey, {}).get("p") == p:
        c = stim.Circuit.from_file(BENCHMARK_DIR / manifest["bb"][mkey]["path"])
    else:
        c = generate_uniform("bb", code_key, p)
    dem_full = c.detector_error_model(ignore_decomposition_failures=True)
    return CircuitSpec(
        key=code_key,
        family="bb",
        distance=distance,
        rounds=distance,
        p=float(p),
        circuit=c,
        dem_full=dem_full,
    )


def build_erasure(d: int, p_tot: float, r_e: float, *, biased: bool = False) -> CircuitSpec:
    """Rotated surface code Z-memory with Wu/Sahay/Chang (p_tot, R_e) heralded erasure channel."""
    manifest = _load_manifest()
    rtag = f"Re{int(round(r_e * 100)):02d}"
    key = f"corr_erasure_d{d}_{rtag}_eta10" if biased else f"erasure_d{d}_{rtag}"
    mkey = f"{key}_p{_p_tag(p_tot)}"
    entry = manifest["erasure"].get(mkey)
    if entry is None or entry["r_e"] != r_e or entry["p"] != p_tot:
        eta = 10.0 if biased else None
        c, flag_ids = generate_erasure(d, p_tot, r_e, eta, blind=False)
        blind_c, _ = generate_erasure(d, p_tot, r_e, eta, blind=True)
        flags = tuple(flag_ids)
    else:
        c = stim.Circuit.from_file(BENCHMARK_DIR / entry["path"])
        blind_c = stim.Circuit.from_file(BENCHMARK_DIR / entry["blind_path"])
        flags = tuple(i for i, xyz in c.get_detector_coordinates().items()
                      if len(xyz) == 3 and xyz[1] == -1)
        if len(flags) != entry["num_flags"]:
            raise ValueError(f"Flag count disagrees with the manifest for {mkey}")
    flag_set = set(flags)
    syndrome_rows = tuple(i for i in range(c.num_detectors) if i not in flag_set)
    if len(syndrome_rows) != blind_c.num_detectors:
        raise ValueError(f"Blind control has different syndrome size for {mkey}")
    dem_full = c.detector_error_model(approximate_disjoint_errors=True, ignore_decomposition_failures=True)
    blind_dem = blind_c.detector_error_model(approximate_disjoint_errors=True, decompose_errors=True)
    return CircuitSpec(
        key=key,
        family="erasure",
        distance=d,
        rounds=d,
        p=float(p_tot),
        circuit=c,
        dem_full=dem_full,
        blind_circuit=blind_c,
        blind_dem=blind_dem,
        flags=flags,
        syndrome_rows=syndrome_rows,
        erasure_fraction=float(r_e),
    )


def build_circuit_spec(circuit_key: str, p: float, *, r_e: float | None = None) -> CircuitSpec:
    if circuit_key.startswith("surface_d"):
        return build_surface_uniform(int(circuit_key.split("d")[1]), p)
    if circuit_key.startswith("color_d"):
        return build_color_uniform(int(circuit_key.split("d")[1]), p)
    if circuit_key in BB_DISTANCES:
        return build_bb_uniform(circuit_key, p)
    if circuit_key.startswith("erasure_d"):
        if r_e is None:
            raise ValueError("erasure circuits require r_e")
        return build_erasure(int(circuit_key.split("d")[1]), p, r_e)
    if circuit_key.startswith("corr_erasure_d"):
        if r_e is None:
            raise ValueError("corr_erasure circuits require r_e")
        return build_erasure(int(circuit_key.split("d")[1]), p, r_e, biased=True)
    raise ValueError(f"Unknown circuit_key: {circuit_key}")
