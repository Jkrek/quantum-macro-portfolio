"""QAOA circuit construction.

    |psi(gamma, beta)> = prod_{l=1..p} U_M(beta_l) U_C(gamma_l) |+>^n

    U_C(gamma) = exp(-i gamma H_C),  H_C = sum h_i Z_i + sum J_ij Z_i Z_j
               = prod RZ_i(2 gamma h_i) * prod RZZ_ij(2 gamma J_ij)
    U_M(beta)  = exp(-i beta sum X_i) = prod RX_i(2 beta)

(RZ(t) = exp(-i t Z/2), RZZ(t) = exp(-i t ZZ/2), RX(t) = exp(-i t X/2).
All cost terms commute, so their order within a layer doesn't matter.)
"""

from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector

from qmp.quantum.hamiltonian import Ising


def qaoa_circuit(ising: Ising, p: int, measure: bool = True):
    """Return (circuit, gammas, betas) with 2p free parameters."""
    n = ising.n
    gammas = ParameterVector("gamma", p)
    betas = ParameterVector("beta", p)
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for layer in range(p):
        for i in range(n):
            if ising.h[i] != 0:
                qc.rz(2 * gammas[layer] * ising.h[i], i)
        for i in range(n):
            for j in range(i + 1, n):
                if ising.J[i, j] != 0:
                    qc.rzz(2 * gammas[layer] * ising.J[i, j], i, j)
        qc.rx(2 * betas[layer], range(n))
    if measure:
        qc.measure_all()
    return qc, gammas, betas


def circuit_stats(circuit: QuantumCircuit, basis_gates=("rz", "sx", "x", "cx")) -> dict:
    """Depth and gate counts after decomposing to a hardware-like basis."""
    compiled = transpile(circuit.remove_final_measurements(inplace=False),
                         basis_gates=list(basis_gates), optimization_level=1)
    ops = compiled.count_ops()
    return {
        "depth": compiled.depth(),
        "two_qubit_gates": int(ops.get("cx", 0)),
        "total_gates": int(sum(ops.values())),
    }
