import stim


def generate_erasure(
    d: int, p_tot: float, r_e: float, eta: float | None = None, *, blind: bool
) -> tuple[stim.Circuit, list[int]]:
    """Build a rotated Z memory with post-CX erasures and residual depolarizing noise.

    Supply eta for the biased four-outcome channel. The blind control replaces
    each heralded channel by its marginal over the four Pauli outcomes.
    """
    if not (0 <= p_tot <= 1 and 0 <= r_e <= 1):
        raise ValueError("Noise and erasure fraction must be probabilities")
    p_p = (1.0 - r_e) * p_tot
    p_e = r_e * p_tot
    if eta is None:
        gate_name = "DEPOLARIZE1" if blind else "HERALDED_ERASE"
        rates = [0.75 * p_e] if blind else [p_e]
    else:
        if eta <= 0:
            raise ValueError("I/Y bias must be positive")
        iy = p_e * (eta / (2 * (eta + 1)))
        xz = p_e * (1 / (2 * (eta + 1)))
        gate_name = "PAULI_CHANNEL_1" if blind else "HERALDED_PAULI_CHANNEL_1"
        rates = [xz, iy, xz] if blind else [iy, xz, iy, xz]
    base = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=d,
        rounds=d,
        after_clifford_depolarization=0,
        after_reset_flip_probability=0,
        before_measure_flip_probability=0,
        before_round_data_depolarization=0,
    ).flattened()
    c = stim.Circuit()
    record: list[int] = []
    new_meas = 0
    detector_count = 0
    flags: list[int] = []
    for inst in base:
        gate = inst.name
        ts = inst.targets_copy()
        if gate in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            ts = [stim.target_rec(record[len(record) + t.value] - new_meas) for t in ts]
        if gate in ("M", "MX", "MR", "MRX"):
            if p_p > 0:
                c.append("Z_ERROR" if gate.endswith("X") else "X_ERROR", ts, p_p)
            record.extend(range(new_meas, new_meas + len(ts)))
            new_meas += len(ts)
        c.append(gate, ts, inst.gate_args_copy())
        if gate == "DETECTOR":
            detector_count += 1
        if gate in ("R", "RX", "MR", "MRX") and p_p > 0:
            c.append("Z_ERROR" if gate.endswith("X") else "X_ERROR", ts, p_p)
        if gate == "H" and p_p > 0:
            c.append("DEPOLARIZE1", ts, p_p)
        if gate == "CX":
            if p_p > 0:
                c.append("DEPOLARIZE2", ts, p_p)
            if p_e > 0:
                c.append(gate_name, ts, rates)
                if not blind:
                    for j, q in enumerate(ts):
                        c.append("DETECTOR", [stim.target_rec(j - len(ts))], [q.value, -1, new_meas + j])
                        flags.append(detector_count)
                        detector_count += 1
                    new_meas += len(ts)
    return c, flags
