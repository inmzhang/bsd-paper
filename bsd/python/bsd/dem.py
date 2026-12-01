"""Canonical Stim DEM extraction, factor preprocessing, and coordinate-free CSS sector bipartition."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix
import stim

_CSS_PAULI_PAIRS = frozenset((0, 2, 3, 4, 11, 14))


def circuit_dem(
    circuit: stim.Circuit,
    *,
    decompose_errors: bool = False,
    approximate_disjoint_errors: bool = False,
) -> stim.DetectorErrorModel:
    return circuit.detector_error_model(
        flatten_loops=True,
        decompose_errors=decompose_errors,
        approximate_disjoint_errors=approximate_disjoint_errors,
    )


def dem_support(targets) -> tuple[tuple[int, ...], tuple[int, ...]]:
    detectors: set[int] = set()
    logicals: set[int] = set()
    for target in targets:
        if target.is_relative_detector_id():
            detectors.symmetric_difference_update((target.val,))
        elif target.is_logical_observable_id():
            logicals.symmetric_difference_update((target.val,))
    return tuple(sorted(detectors)), tuple(sorted(logicals))


def dem_columns(dem: stim.DetectorErrorModel):
    for inst in dem.flattened():
        if inst.type == "error":
            yield (*dem_support(inst.targets_copy()), float(inst.args_copy()[0]))


def sparse_from_supports(supports: Iterable[Iterable[int]], num_rows: int) -> csc_matrix:
    indices: list[int] = []
    indptr = [0]
    for item in supports:
        indices.extend(item)
        indptr.append(len(indices))
    return csc_matrix(
        (np.ones(len(indices), dtype=np.uint8), indices, indptr),
        shape=(num_rows, len(indptr) - 1),
    )


def dem_to_canonical_matrices(
    dem: stim.DetectorErrorModel, merge_mode: str = "none"
) -> tuple[csc_matrix, csc_matrix, np.ndarray]:
    entries = list(dem_columns(dem))
    if merge_mode == "identical_det_and_obs":
        merged: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}
        for d, l, p in entries:
            old = merged.get((d, l), 0.0)
            merged[d, l] = old * (1.0 - p) + p * (1.0 - old)
        entries = [(d, l, p) for (d, l), p in merged.items()]
    elif merge_mode != "none":
        raise ValueError(f"Unsupported merge_mode: {merge_mode}")
    return (
        sparse_from_supports((d for d, _, _ in entries), dem.num_detectors),
        sparse_from_supports((l for _, l, _ in entries), dem.num_observables),
        np.array([p for _, _, p in entries], dtype=np.float64),
    )


def _binary_csc(mat: csc_matrix) -> csc_matrix:
    """Canonical GF(2) support, including repeated or explicitly stored zero entries."""
    if not np.all((mat.data == 0) | (mat.data == 1)):
        raise ValueError("incidence matrices must have binary entries")
    # Cast before format conversion so duplicate bool entries add as integers.
    mat = mat.astype(np.uint8, copy=False).tocsc()
    if mat.has_canonical_format and np.all(mat.data == 1):
        return mat
    mat = mat.copy()
    mat.sum_duplicates()
    mat.data %= 2
    mat.eliminate_zeros()
    return mat


def matrix_supports(mat: csc_matrix) -> list[tuple[int, ...]]:
    mat = _binary_csc(mat)
    return [
        tuple(map(int, mat.indices[a:b]))
        for a, b in zip(mat.indptr[:-1], mat.indptr[1:])
    ]


def matrices_to_dem(D: csc_matrix, L: csc_matrix, p: np.ndarray) -> stim.DetectorErrorModel:
    dem = stim.DetectorErrorModel()
    for d, l, prob in zip(matrix_supports(D), matrix_supports(L), p, strict=True):
        dem.append(
            "error",
            float(prob),
            [stim.DemTarget.relative_detector_id(i) for i in d]
            + [stim.DemTarget.logical_observable_id(i) for i in l],
        )
    if D.shape[0]:
        dem.append("detector", [], [stim.DemTarget.relative_detector_id(D.shape[0] - 1)])
    if L.shape[0]:
        dem.append(
            "logical_observable", [], [stim.DemTarget.logical_observable_id(L.shape[0] - 1)]
        )
    return dem


def mask(indices: Iterable[int]) -> int:
    val = 0
    for i in indices:
        val |= 1 << int(i)
    return val


def row_mask(bit_vec: np.ndarray) -> int:
    return int.from_bytes(np.packbits(np.asarray(bit_vec, dtype=np.uint8), bitorder="little").tobytes(), "little")


def bits(value: int, width: int) -> np.ndarray:
    if width == 0:
        return np.empty(0, dtype=np.uint8)
    raw = np.frombuffer(int(value).to_bytes((width + 7) // 8, "little"), dtype=np.uint8)
    return np.unpackbits(raw, count=width, bitorder="little")


def supp_tuple(bitmask: int) -> tuple[int, ...]:
    out: list[int] = []
    v = int(bitmask)
    while v:
        b = v & -v
        out.append(b.bit_length() - 1)
        v ^= b
    return tuple(out)


def xor_prob(p: float, q: float) -> float:
    return p * (1.0 - q) + (1.0 - p) * q


def null_basis(supports: Iterable[int], num_rows: int) -> tuple[int, ...]:
    """Left-nullspace parity-check rows of D over GF(2) for exact reachability tests."""
    echelon: dict[int, int] = {}
    for value in supports:
        while value:
            pivot = value.bit_length() - 1
            if pivot not in echelon:
                echelon[pivot] = value
                break
            value ^= echelon[pivot]
        if len(echelon) == num_rows:
            return ()
    checks: list[int] = []
    pivot_rows = sorted(echelon)
    for row in set(range(num_rows)) - echelon.keys():
        check = 1 << row
        for pivot in pivot_rows:
            if (echelon[pivot] & check).bit_count() & 1:
                check |= 1 << pivot
        checks.append(check)
    return tuple(checks)


@dataclass
class Factors:
    D: csc_matrix
    L: csc_matrix
    p: np.ndarray
    active: np.ndarray
    base: np.ndarray
    s_off: np.ndarray
    l_off: np.ndarray
    Z_0: dict[int, Fraction]
    ell_0_mle: int

    def reconstruct(self, reduced: np.ndarray) -> np.ndarray:
        original = self.base.copy()
        original[self.active] ^= reduced
        return original


def preprocess_dem_factors(
    D: csc_matrix, L: csc_matrix, p: np.ndarray, *, complement: bool = True, factor_zero: bool = True
) -> Factors:
    D, L = _binary_csc(D), _binary_csc(L)
    p = np.asarray(p, dtype=np.float64)
    if p.shape != (D.shape[1],) or L.shape[1] != len(p):
        raise ValueError("D, L and priors must have the same column count")
    if not np.all((p >= 0) & (p <= 1)):
        raise ValueError("priors must be finite probabilities")
    zero = D.getnnz(axis=0) == 0 if factor_zero else np.zeros(len(p), dtype=bool)
    Z_0: dict[int, Fraction] = {0: Fraction(1)}
    ell_0_mle = 0
    base = ((p == 1.0) | (complement & (p > 0.5))).astype(np.uint8)
    for j in np.flatnonzero(zero):
        logical = mask(L.indices[L.indptr[j] : L.indptr[j + 1]])
        q = Fraction(str(float(p[j])))
        values: dict[int, Fraction] = defaultdict(Fraction)
        for ell, mass in Z_0.items():
            if q < 1:
                values[ell] += (1 - q) * mass
            if q:
                values[ell ^ logical] += q * mass
        Z_0 = dict(values)
        if q > Fraction(1, 2):
            ell_0_mle ^= logical
        base[j] = int(q > Fraction(1, 2))
    active = np.flatnonzero((p > 0.0) & (p < 1.0) & ~zero)
    return Factors(
        D=D[:, active],
        L=L[:, active],
        p=np.where(base[active], 1.0 - p[active], p[active]),
        active=active,
        base=base,
        s_off=np.asarray((D @ base) % 2, dtype=np.uint8).ravel(),
        l_off=np.asarray((L @ base) % 2, dtype=np.uint8).ravel(),
        Z_0=Z_0,
        ell_0_mle=ell_0_mle,
    )


def herald_sites(flat: stim.Circuit) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Map HERALDED_ERASE measurement sites to their single-record flag detectors."""
    measurements = 0
    detector = 0
    sites: list[tuple[int, float]] = []
    flags: dict[int, list[int]] = {}
    herald_records: set[int] = set()
    for inst in flat:
        targets = inst.targets_copy()
        flag_detector = inst.name == "DETECTOR" and len(targets) == 1
        if not flag_detector and any(t.is_measurement_record_target and
                                     measurements + t.value in herald_records for t in targets):
            raise ValueError("Herald records used as controls or in parity expressions require a conditional offset")
        if inst.name == "HERALDED_ERASE":
            (p,) = inst.gate_args_copy()
            herald_records.update(range(measurements, measurements + len(targets)))
            sites.extend((measurements + j, float(p)) for j in range(len(targets)))
            measurements += len(targets)
        elif inst.name == "HERALDED_PAULI_CHANNEL_1":
            p_tot = float(sum(inst.gate_args_copy()))
            herald_records.update(range(measurements, measurements + len(targets)))
            sites.extend((measurements + j, p_tot) for j in range(len(targets)))
            measurements += len(targets)
        elif stim.gate_data(inst.name).produces_measurements:
            measurements += stim.Circuit(str(inst)).num_measurements
        elif inst.name == "DETECTOR":
            if len(targets) == 1:
                flags.setdefault(measurements + targets[0].value, []).append(detector)
            detector += 1
    if any(len(flags.get(rec, ())) != 1 for rec, _ in sites):
        raise ValueError("Each HERALDED_ERASE site requires one single-record flag detector")
    return tuple(flags[rec][0] for rec, _ in sites), tuple(p for _, p in sites)


def classify_css_components(
    circuit: stim.Circuit,
) -> tuple[list[tuple[tuple[int, ...], tuple[int, ...]]], tuple[int, ...]]:
    """Coordinate-free CSS connected-component partition of detectors and logical observables.

    Under a separated single-qubit X/Z noise probe (removing single-error cross-sector generators
    while preserving Clifford propagation), any sector-aligned CSS circuit splits into disjoint
    detector+observable components:
      - Single-basis circuits yield one logical-bearing component
        `(V_prim, L_all)` and one witness component `(V_opp, ())`.
      - Two-basis circuits yield two logical-bearing components
        `(V_A, L_A)` and `(V_B, L_B)`, enabling symmetric bidirectional BSD conditioning.
    """
    flat = circuit.flattened()
    heralds, _ = herald_sites(flat)
    herald_set = set(heralds)
    probe = stim.Circuit()
    for inst in flat:
        gate = inst.name
        ts, ps = inst.targets_copy(), inst.gate_args_copy()
        if gate in ("DEPOLARIZE1", "DEPOLARIZE2"):
            p1 = min(0.25, ps[0])
            probe.append("X_ERROR", ts, p1)
            probe.append("Z_ERROR", ts, p1)
        elif gate in ("PAULI_CHANNEL_1", "PAULI_CHANNEL_2"):
            probe.append("X_ERROR", ts, 0.01)
            probe.append("Z_ERROR", ts, 0.01)
        elif gate == "HERALDED_ERASE":
            probe.append(gate, ts, 0)
        elif gate == "HERALDED_PAULI_CHANNEL_1":
            probe.append(gate, ts, [0, 0, 0, 0])
        else:
            probe.append(inst)

    nd = flat.num_detectors
    nl = flat.num_observables
    adj: list[set[int]] = [set() for _ in range(nd + nl)]
    for detectors, logicals, _ in dem_columns(
        circuit_dem(probe, approximate_disjoint_errors=True)
    ):
        nodes = [d for d in detectors if d not in herald_set] + [nd + l for l in logicals]
        for u in nodes[1:]:
            adj[nodes[0]].add(u)
            adj[u].add(nodes[0])

    seen: set[int] = set(herald_set)
    comps: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    for start in range(nd + nl):
        if start in seen:
            continue
        queue = deque([start])
        seen.add(start)
        c_dets: list[int] = []
        c_obs: list[int] = []
        while queue:
            u = queue.popleft()
            if u < nd:
                c_dets.append(u)
            else:
                c_obs.append(u - nd)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    queue.append(v)
        comps.append((tuple(sorted(c_dets)), tuple(sorted(c_obs))))
    return comps, heralds


def filter_dem_observables(
    dem: stim.DetectorErrorModel,
    keep_obs: Iterable[int],
) -> stim.DetectorErrorModel:
    """Return a DEM preserving all detectors and errors while retaining only `keep_obs` (remapped 0..k-1)."""
    keep_tuple = tuple(int(o) for o in keep_obs)
    obs_map = {old: new for new, old in enumerate(keep_tuple)}
    out = stim.DetectorErrorModel()
    for inst in dem.flattened():
        if inst.type == "error":
            targs = []
            for t in inst.targets_copy():
                if t.is_relative_detector_id():
                    targs.append(t)
                elif t.is_logical_observable_id() and t.val in obs_map:
                    targs.append(stim.DemTarget.logical_observable_id(obs_map[t.val]))
            out.append("error", inst.args_copy(), targs)
        elif inst.type == "detector":
            out.append(inst)
        elif inst.type == "logical_observable":
            val = inst.targets_copy()[0].val
            if val in obs_map:
                out.append("logical_observable", [], [stim.DemTarget.logical_observable_id(obs_map[val])])
    if dem.num_detectors:
        out.append("detector", [], [stim.DemTarget.relative_detector_id(dem.num_detectors - 1)])
    if keep_tuple:
        out.append("logical_observable", [], [stim.DemTarget.logical_observable_id(len(keep_tuple) - 1)])
    return out


def classify_css_sectors(
    circuit: stim.Circuit,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Coordinate-free CSS sector bipartition via a separated X/Z noise probe."""
    flat = circuit.flattened()
    heralds, _ = herald_sites(flat)
    herald_set = set(heralds)
    probe = stim.Circuit()
    for inst in flat:
        gate = inst.name
        ts, ps = inst.targets_copy(), inst.gate_args_copy()
        if gate in ("DEPOLARIZE1", "DEPOLARIZE2"):
            p1 = min(0.25, ps[0])
            probe.append("X_ERROR", ts, p1)
            probe.append("Z_ERROR", ts, p1)
        elif gate in ("PAULI_CHANNEL_1", "PAULI_CHANNEL_2"):
            probe.append("X_ERROR", ts, 0.01)
            probe.append("Z_ERROR", ts, 0.01)
        elif gate == "HERALDED_ERASE":
            probe.append(gate, ts, 0)
        elif gate == "HERALDED_PAULI_CHANNEL_1":
            probe.append(gate, ts, [0, 0, 0, 0])
        else:
            probe.append(inst)

    adjacent: list[set[int]] = [set() for _ in range(flat.num_detectors)]
    primary: set[int] = set()
    for detectors, logicals, _ in dem_columns(
        circuit_dem(probe, approximate_disjoint_errors=True)
    ):
        rows = [d for d in detectors if d not in herald_set]
        if logicals:
            primary.update(rows)
        for d in rows[1:]:
            adjacent[rows[0]].add(d)
            adjacent[d].add(rows[0])
    queue = deque(primary)
    while queue:
        for d in adjacent[queue.popleft()] - primary:
            primary.add(d)
            queue.append(d)
    opposite = set(range(flat.num_detectors)) - primary - herald_set
    return tuple(sorted(primary)), tuple(sorted(opposite)), heralds


def complement_high_probs(
    p_vec: np.ndarray,
    z_supps: list[tuple[int, ...]],
    z_ls: list[int],
    s_z: np.ndarray,
    *,
    ceiling: float = 0.5,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Exact complement of any primary column with p > 0.5 into (s_z_eff, l_flip, p_eff <= 0.5)."""
    high = np.flatnonzero(p_vec > 0.5)
    if len(high) == 0:
        return s_z, 0, np.clip(p_vec, 1e-12, ceiling)
    s_eff = s_z.copy()
    p_eff = p_vec.copy()
    l_flip = 0
    for j in high:
        ji = int(j)
        p_eff[ji] = 1.0 - p_eff[ji]
        for r in z_supps[ji]:
            s_eff[r] ^= 1
        l_flip ^= z_ls[ji]
    return s_eff, l_flip, np.clip(p_eff, 1e-12, ceiling)


@dataclass
class SectorGraph:
    """Canonical two-sector bipartition of a Stim DEM ready for Rust CavityEngine."""

    D: csc_matrix
    L: csc_matrix
    p: np.ndarray
    factors: Factors
    det_l_off: int
    nl: int
    primary: np.ndarray
    opposite: np.ndarray
    U_null: tuple[int, ...]
    z_labels: list[tuple[int, int]]
    z_supps: list[tuple[int, ...]]
    z_ls: list[int]
    zD: csc_matrix
    zL: csc_matrix
    p_base_z: np.ndarray
    fps: tuple[int, ...]
    p_pure: np.ndarray
    p_marg: np.ndarray
    x_check: csr_matrix
    x_weights: np.ndarray
    bridge_fp: np.ndarray
    bridge_z: np.ndarray
    bridge_p: np.ndarray
    bridge_ptr: np.ndarray
    bridge_by_z: np.ndarray
    bypass: bool


def build_sector_graph(
    circuit: stim.Circuit | None,
    full_dem: stim.DetectorErrorModel | None = None,
    *,
    matrices: tuple[csc_matrix, csc_matrix, np.ndarray] | None = None,
    sector_map: tuple[Iterable[int], Iterable[int], Iterable[int]] | None = None,
) -> SectorGraph:
    if matrices is None:
        if full_dem is None:
            if circuit is None:
                raise ValueError("Provide at least one of circuit, full_dem, or matrices")
            full_dem = circuit_dem(circuit)
        D, L, p = dem_to_canonical_matrices(full_dem)
    else:
        D, L, p = matrices

    f = preprocess_dem_factors(D, L, p)
    det_l_off = row_mask(f.l_off) ^ f.ell_0_mle
    nl = int(L.shape[0])
    nd = int(D.shape[0])

    if sector_map is None:
        sector_map = (tuple(range(nd)), (), ()) if circuit is None else classify_css_sectors(circuit)
    primary_t, opposite_t, heralds_t = (tuple(map(int, sec)) for sec in sector_map)
    if sorted(primary_t + opposite_t + heralds_t) != list(range(nd)):
        raise ValueError("sector_map must form a partition of 0..num_detectors-1")
    if heralds_t:
        raise ValueError("Use bsd.erasure for circuits with HERALDED_ERASE flags")

    primary = np.asarray(primary_t, dtype=np.intp)
    opposite = np.asarray(opposite_t, dtype=np.intp)
    supports = matrix_supports(f.D)
    logicals = matrix_supports(f.L)
    U_null = null_basis((mask(s) for s in supports), nd)

    zx = {d: i for i, d in enumerate(primary_t)}
    xx = {d: i for i, d in enumerate(opposite_t)}

    z_labels: list[tuple[int, int]] = []
    p_base: list[float] = []
    z_at: dict[tuple[int, int], int] = {}
    pure_x: list[tuple[int, float]] = []
    bridges: list[tuple[int, int, float]] = []

    def z_col(z_mask: int, l_mask: int) -> int:
        key = (z_mask, l_mask)
        idx = z_at.get(key)
        if idx is None:
            idx = len(z_labels)
            z_at[key] = idx
            z_labels.append(key)
            p_base.append(0.0)
        return idx

    for ds, ls, prob in zip(supports, logicals, f.p):
        z_m = mask(zx[d] for d in ds if d in zx)
        x_m = mask(xx[d] for d in ds if d in xx)
        l_m = mask(ls)
        pf = float(prob)
        if x_m and not z_m:
            if l_m:
                raise ValueError("Opposite-only mechanism flips a primary logical observable")
            pure_x.append((x_m, pf))
        elif x_m:
            bridges.append((x_m, z_col(z_m, l_m), pf))
        else:
            u = z_col(z_m, l_m)
            p_base[u] = xor_prob(p_base[u], pf)

    p_base_z = np.asarray(p_base, dtype=np.float64)
    bypass = len(bridges) == 0
    fps = tuple(sorted({x for x, _ in pure_x} | {x for x, _, _ in bridges}))
    fp_at = {fp: i for i, fp in enumerate(fps)}

    p_pure = np.zeros(len(fps), dtype=np.float64)
    p_marg = np.zeros(len(fps), dtype=np.float64)
    by_z: list[list[int]] = [[] for _ in z_labels]
    for x_m, pf in pure_x:
        fi = fp_at[x_m]
        p_pure[fi] = p_marg[fi] = xor_prob(p_pure[fi], pf)
    for j, (x_m, u, pf) in enumerate(bridges):
        fi = fp_at[x_m]
        p_marg[fi] = xor_prob(p_marg[fi], pf)
        by_z[u].append(j)

    bridge_fp = np.asarray([fp_at[x] for x, _, _ in bridges], dtype=np.int32)
    bridge_z = np.asarray([u for _, u, _ in bridges], dtype=np.int32)
    bridge_p = np.asarray([pf for _, _, pf in bridges], dtype=np.float64)
    bridge_ptr = np.asarray([0, *np.cumsum([len(items) for items in by_z])], dtype=np.int32)
    bridge_by_z = np.asarray([j for items in by_z for j in items], dtype=np.int32)

    x_check = sparse_from_supports((supp_tuple(fp) for fp in fps), len(opposite_t)).tocsr()
    x_weights = (
        np.log1p(-p_marg) - np.log(p_marg)
        if len(fps) > 0
        else np.empty(0, dtype=np.float64)
    )

    z_supps = [supp_tuple(d) for d, _ in z_labels]
    z_ls = [int(l) for _, l in z_labels]
    zD = sparse_from_supports(z_supps, len(primary_t))
    zL = sparse_from_supports((supp_tuple(l) for l in z_ls), nl)

    return SectorGraph(
        D=D,
        L=L,
        p=p,
        factors=f,
        det_l_off=det_l_off,
        nl=nl,
        primary=primary,
        opposite=opposite,
        U_null=U_null,
        z_labels=z_labels,
        z_supps=z_supps,
        z_ls=z_ls,
        zD=zD,
        zL=zL,
        p_base_z=p_base_z,
        fps=fps,
        p_pure=p_pure,
        p_marg=p_marg,
        x_check=x_check,
        x_weights=x_weights,
        bridge_fp=bridge_fp,
        bridge_z=bridge_z,
        bridge_p=bridge_p,
        bridge_ptr=bridge_ptr,
        bridge_by_z=bridge_by_z,
        bypass=bypass,
    )
