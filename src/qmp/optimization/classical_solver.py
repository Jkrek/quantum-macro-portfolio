"""Classical QUBO solvers: exact enumeration and simulated annealing."""

import time
from dataclasses import dataclass, field

import numpy as np

from qmp.optimization.qubo import QUBO, all_bitstrings


@dataclass
class SolverResult:
    x: np.ndarray
    energy: float
    runtime_s: float
    method: str
    info: dict = field(default_factory=dict)


@dataclass
class ExactLandscape:
    """Energy of every one of the 2^n assignments (index = little-endian bits)."""
    bitstrings: np.ndarray
    energies: np.ndarray
    feasible: np.ndarray

    @property
    def e_min(self) -> float:
        return float(self.energies.min())

    @property
    def e_max(self) -> float:
        return float(self.energies.max())

    def optimal_mask(self, atol: float = 1e-9) -> np.ndarray:
        return np.isclose(self.energies, self.e_min, rtol=0, atol=atol)


def enumerate_landscape(qubo: QUBO) -> ExactLandscape:
    X = all_bitstrings(qubo.n)
    return ExactLandscape(X, qubo.evaluate(X), qubo.is_feasible(X))


def brute_force(qubo: QUBO) -> SolverResult:
    """Exact solution by evaluating all 2^n assignments (practical to n ~ 25)."""
    t0 = time.perf_counter()
    land = enumerate_landscape(qubo)
    best = int(np.argmin(land.energies))
    return SolverResult(land.bitstrings[best], float(land.energies[best]),
                        time.perf_counter() - t0, "brute_force",
                        {"n_evaluations": len(land.energies)})


def simulated_annealing(qubo: QUBO, n_sweeps: int = 1000, n_reads: int = 64,
                        t_start: float | None = None, t_end: float | None = None,
                        seed: int | None = None) -> SolverResult:
    """Single-bit-flip Metropolis annealing, run on `n_reads` chains in parallel.

    Temperatures decay geometrically from t_start to t_end. Defaults scale with
    the largest possible single-flip energy change so the schedule adapts to
    the QUBO's units.

    Note: with a cardinality penalty every feasible assignment is a local
    minimum under single flips (leaving it costs ~P), so each chain tends to
    freeze into whichever feasible portfolio it reaches first. The fraction of
    reads that hit the optimum (info["read_energies"]) is the fair analogue of
    QAOA's probability of sampling the optimum.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    Q, n = qubo.Q, qubo.n
    diag = np.diag(Q)
    off = Q - np.diag(diag)

    max_delta = float((np.abs(diag) + 2 * np.abs(off).sum(axis=1)).max())
    t_start = t_start if t_start is not None else max_delta
    t_end = t_end if t_end is not None else max_delta * 1e-4
    temps = np.geomspace(t_start, t_end, n_sweeps)

    X = rng.integers(0, 2, size=(n_reads, n)).astype(float)
    field_ = X @ off                      # sum_{j != i} Q_ij x_j for every chain
    for T in temps:
        for i in rng.permutation(n):
            sign = 1 - 2 * X[:, i]        # +1 for a 0->1 flip, -1 for 1->0
            delta = sign * (diag[i] + 2 * field_[:, i])
            accept = (delta <= 0) | (rng.random(n_reads) < np.exp(-np.clip(delta, 0, None) / T))
            if accept.any():
                X[accept, i] += sign[accept]
                field_[accept] += np.outer(sign[accept], off[i])

    energies = qubo.evaluate(X)
    best = int(np.argmin(energies))
    return SolverResult(X[best].astype(int), float(energies[best]),
                        time.perf_counter() - t0, "simulated_annealing",
                        {"n_reads": n_reads, "n_sweeps": n_sweeps,
                         "reads": X.astype(int), "read_energies": energies})
