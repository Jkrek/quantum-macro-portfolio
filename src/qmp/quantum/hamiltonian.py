"""QUBO -> Ising model -> Pauli-Z Hamiltonian.

Substituting x_i = (1 - z_i) / 2 with z_i in {-1, +1} turns
    f(x) = x^T Q x + c
into
    E(z) = sum_i h_i z_i + sum_{i<j} J_ij z_i z_j + c'
with
    h_i  = -1/2 * sum_j Q_ij
    J_ij =  1/2 * Q_ij                      (i < j, Q symmetric)
    c'   =  c + 1/4 * (sum_ij Q_ij + trace Q)

Replacing z_i by the Pauli operator Z_i gives a Hamiltonian that is diagonal
in the computational basis. |0> has Z = +1 (x = 0) and |1> has Z = -1 (x = 1),
so measuring qubit i directly reads out x_i.
"""

from dataclasses import dataclass

import numpy as np
from qiskit.quantum_info import SparsePauliOp

from qmp.optimization.qubo import QUBO


@dataclass
class Ising:
    h: np.ndarray        # (n,) local fields
    J: np.ndarray        # (n, n) couplings, strictly upper triangular
    offset: float

    @property
    def n(self) -> int:
        return len(self.h)

    def evaluate(self, z):
        Z = np.atleast_2d(np.asarray(z, dtype=float))
        energies = Z @ self.h + np.einsum("bi,ij,bj->b", Z, self.J, Z) + self.offset
        return float(energies[0]) if np.ndim(z) == 1 else energies

    def scaled(self, factor: float) -> "Ising":
        return Ising(self.h * factor, self.J * factor, self.offset * factor)

    @property
    def max_abs_coefficient(self) -> float:
        return float(max(np.abs(self.h).max(), np.abs(self.J).max()))


def qubo_to_ising(qubo: QUBO) -> Ising:
    Q = qubo.Q
    h = -0.5 * Q.sum(axis=1)
    J = np.triu(0.5 * Q, k=1)
    offset = qubo.offset + 0.25 * (Q.sum() + np.trace(Q))
    return Ising(h, J, float(offset))


def bits_to_spins(x):
    return 1 - 2 * np.asarray(x)


def ising_to_pauli(ising: Ising, include_offset: bool = True) -> SparsePauliOp:
    terms = [("Z", [i], ising.h[i]) for i in range(ising.n) if ising.h[i] != 0]
    rows, cols = np.nonzero(ising.J)
    terms += [("ZZ", [int(i), int(j)], ising.J[i, j]) for i, j in zip(rows, cols)]
    if include_offset:
        terms.append(("", [], ising.offset))
    return SparsePauliOp.from_sparse_list(terms, num_qubits=ising.n).simplify()
