"""QAOA circuit construction, with a choice of mixer.

    |psi(gamma, beta)> = prod_{l=1..p} U_M(beta_l) U_C(gamma_l) |init>

    U_C(gamma) = exp(-i gamma H_C),  H_C = sum h_i Z_i + sum J_ij Z_i Z_j
               = prod RZ_i(2 gamma h_i) * prod RZZ_ij(2 gamma J_ij)

Mixers
------
"x" (standard):
    |init> = |+>^n  (uniform over all 2^n assignments)
    U_M(beta) = exp(-i beta sum_i X_i) = prod RX_i(2 beta)
    Explores every assignment, so cardinality must be enforced by a penalty.

"xy_ring" / "xy_complete" (constraint preserving):
    |init> = |D^n_k>, the equal superposition of all C(n, k) assignments with
    exactly k ones (a Dicke state)
    U_M(beta) = exp(-i beta sum_{(i,j) in E} (X_i X_j + Y_i Y_j))
              ~ prod RXX_ij(2 beta) RYY_ij(2 beta)      (Trotterized)
    Each XX+YY term commutes with the total Hamming weight, so the state never
    leaves the k-asset subspace: every measurement is a valid portfolio and no
    penalty term is needed. The ring uses n edges (cheap, weaker mixing); the
    complete graph uses n(n-1)/2 edges (better mixing, deeper circuit).

(RZ(t) = exp(-i t Z/2), RZZ(t) = exp(-i t ZZ/2), RX(t) = exp(-i t X/2),
RXX(t) = exp(-i t XX/2). Cost terms all commute, so their order is free;
XY terms on overlapping edges do not, hence the Trotter approximation.)
"""

from math import comb

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector

from qmp.optimization.qubo import feasible_bitstrings
from qmp.quantum.hamiltonian import Ising

MIXERS = ("x", "xy_ring", "xy_complete")
PREP_LABEL = "dicke_prep"


def dicke_statevector(n: int, k: int) -> np.ndarray:
    """|D^n_k>: equal amplitude on every assignment with exactly k ones."""
    vector = np.zeros(2**n)
    vector[feasible_bitstrings(n, k)] = 1.0 / np.sqrt(comb(n, k))
    return vector


def initial_statevector(n: int, mixer: str, k: int | None) -> np.ndarray:
    if mixer == "x":
        return np.full(2**n, 2.0 ** (-n / 2))
    if k is None:
        raise ValueError(f"mixer {mixer!r} needs k (the number of assets to select)")
    return dicke_statevector(n, k)


def mixer_edges(n: int, mixer: str) -> list[tuple[int, int]]:
    """Ring edges are split by parity so non-overlapping pairs run in parallel."""
    if mixer == "xy_ring":
        edges = [(i, (i + 1) % n) for i in range(n)]
        return [e for e in edges if e[0] % 2 == 0] + [e for e in edges if e[0] % 2 == 1]
    if mixer == "xy_complete":
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    raise ValueError(f"unknown mixer {mixer!r}; expected one of {MIXERS}")


def qaoa_circuit(ising: Ising, p: int, mixer: str = "x", k: int | None = None,
                 include_prep: bool = True, measure: bool = False):
    """Return (circuit, gammas, betas) with 2p free parameters.

    With include_prep=False the circuit starts at |0...0> and the caller is
    expected to supply the initial state (faster: state preparation is fixed,
    so it can be applied once outside the optimization loop).
    """
    if mixer not in MIXERS:
        raise ValueError(f"unknown mixer {mixer!r}; expected one of {MIXERS}")
    n = ising.n
    gammas, betas = ParameterVector("gamma", p), ParameterVector("beta", p)
    qc = QuantumCircuit(n)

    if include_prep:
        if mixer == "x":
            qc.h(range(n))
        else:
            qc.prepare_state(dicke_statevector(n, k), range(n), label=PREP_LABEL)

    edges = mixer_edges(n, mixer) if mixer != "x" else []
    for layer in range(p):
        for i in range(n):
            if ising.h[i] != 0:
                qc.rz(2 * gammas[layer] * ising.h[i], i)
        for i in range(n):
            for j in range(i + 1, n):
                if ising.J[i, j] != 0:
                    qc.rzz(2 * gammas[layer] * ising.J[i, j], i, j)
        if mixer == "x":
            qc.rx(2 * betas[layer], range(n))
        else:
            for i, j in edges:
                qc.rxx(2 * betas[layer], i, j)
                qc.ryy(2 * betas[layer], i, j)

    if measure:
        qc.measure_all()
    return qc, gammas, betas


def circuit_stats(circuit: QuantumCircuit, basis_gates=("rz", "sx", "x", "cx")) -> dict:
    """Depth and gate counts after decomposing to a hardware-like basis.

    State preparation is excluded: the exact Dicke preparation used here is a
    simulator convenience, and a real device would use the linear-depth
    Baertschi-Eidenbenz construction instead. These numbers therefore describe
    the p cost/mixer layers, which is what the depth experiments vary.
    """
    stripped = circuit.remove_final_measurements(inplace=False)
    stripped.data = [
        inst for inst in stripped.data
        if inst.operation.label != PREP_LABEL and inst.operation.name
        not in ("state_preparation", "initialize")
    ]
    compiled = transpile(stripped, basis_gates=list(basis_gates), optimization_level=1)
    ops = compiled.count_ops()
    return {
        "depth": compiled.depth(),
        "two_qubit_gates": int(ops.get("cx", 0)),
        "total_gates": int(sum(ops.values())),
    }
