"""Noise models for simulating QAOA on imperfect hardware.

Two families, both expressed in the basis a real device actually runs:
  * depolarizing_noise_model: gate infidelity + readout error, the simplest
    knob for "how much noise before the answer is worthless?"
  * thermal_noise_model: T1/T2 relaxation and dephasing during finite-duration
    gates, which penalizes *deep* circuits specifically — the effect that
    limits QAOA depth on real machines.
"""

from qiskit_aer.noise import (
    NoiseModel,
    ReadoutError,
    depolarizing_error,
    thermal_relaxation_error,
)

BASIS_GATES = ["rz", "sx", "x", "cx"]
ONE_QUBIT_GATES = ["sx", "x"]          # rz is virtual (frame change), so it is error-free


def depolarizing_noise_model(two_qubit_error: float = 0.01,
                             one_qubit_error: float | None = None,
                             readout_error: float = 0.0) -> NoiseModel:
    """Depolarizing error on gates plus symmetric measurement bit-flips.

    Defaults follow current superconducting hardware, where two-qubit gates are
    roughly 10x noisier than one-qubit gates.
    """
    one_qubit_error = two_qubit_error / 10 if one_qubit_error is None else one_qubit_error
    model = NoiseModel(basis_gates=BASIS_GATES)
    if one_qubit_error > 0:
        model.add_all_qubit_quantum_error(depolarizing_error(one_qubit_error, 1), ONE_QUBIT_GATES)
    if two_qubit_error > 0:
        model.add_all_qubit_quantum_error(depolarizing_error(two_qubit_error, 2), ["cx"])
    if readout_error > 0:
        p = readout_error
        model.add_all_qubit_readout_error(ReadoutError([[1 - p, p], [p, 1 - p]]))
    return model


def thermal_noise_model(t1_us: float = 100.0, t2_us: float = 80.0,
                        one_qubit_ns: float = 35.0, two_qubit_ns: float = 300.0,
                        readout_error: float = 0.0) -> NoiseModel:
    """Amplitude damping + dephasing accumulated over gate durations.

    Physical requirement: T2 <= 2 * T1.
    """
    if t2_us > 2 * t1_us:
        raise ValueError(f"T2 ({t2_us} us) cannot exceed 2 * T1 ({2 * t1_us} us)")
    t1_ns, t2_ns = t1_us * 1e3, t2_us * 1e3
    model = NoiseModel(basis_gates=BASIS_GATES)
    one_qubit = thermal_relaxation_error(t1_ns, t2_ns, one_qubit_ns)
    two_qubit = thermal_relaxation_error(t1_ns, t2_ns, two_qubit_ns).expand(
        thermal_relaxation_error(t1_ns, t2_ns, two_qubit_ns))
    model.add_all_qubit_quantum_error(one_qubit, ONE_QUBIT_GATES)
    model.add_all_qubit_quantum_error(two_qubit, ["cx"])
    if readout_error > 0:
        p = readout_error
        model.add_all_qubit_readout_error(ReadoutError([[1 - p, p], [p, 1 - p]]))
    return model
