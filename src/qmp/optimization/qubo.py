"""Binary asset selection as a QUBO.

Decision variables x_i in {0, 1} (1 = hold asset i). The selected assets are
held in equal weight w = x / K, so the objective is the Markowitz objective
of the portfolio actually held, plus a cardinality penalty:

    f(x) = lambda * (x/K)^T Sigma (x/K) - mu^T (x/K) + P * (sum_i x_i - K)^2

For fixed K this is exactly the project-spec objective
lambda' x^T Sigma x - mu^T x + P' (sum x - K)^2 with lambda' = lambda / K and
P' = K * P, up to an overall 1/K scale — so the minimizer is the same, but
energies here read directly as (risk penalty - expected return) of the
held portfolio.

Everything is stored as f(x) = x^T Q x + offset with Q symmetric. Because
x_i^2 = x_i, linear terms live on Q's diagonal.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class QUBO:
    Q: np.ndarray            # symmetric (n, n)
    offset: float
    labels: list[str]
    k: int | None = None     # required number of selected assets, if constrained
    penalty: float = 0.0

    @property
    def n(self) -> int:
        return self.Q.shape[0]

    def evaluate(self, x):
        """Energy of one bitstring (1-D) or a batch of bitstrings (2-D rows)."""
        X = np.atleast_2d(np.asarray(x, dtype=float))
        energies = np.einsum("bi,ij,bj->b", X, self.Q, X) + self.offset
        return float(energies[0]) if np.ndim(x) == 1 else energies

    def is_feasible(self, x):
        X = np.atleast_2d(x)
        feasible = np.ones(len(X), bool) if self.k is None else X.sum(axis=1) == self.k
        return bool(feasible[0]) if np.ndim(x) == 1 else feasible

    def selected(self, x) -> list[str]:
        return [label for label, bit in zip(self.labels, x) if bit]


def all_bitstrings(n: int) -> np.ndarray:
    """All 2^n assignments as rows; row index b has x_i = bit i of b.

    This matches Qiskit's little-endian ordering: statevector amplitude b
    corresponds to qubit i being |x_i>.
    """
    return (np.arange(2**n)[:, None] >> np.arange(n)) & 1


def minimum_safe_penalty(Q_objective: np.ndarray) -> float:
    """Smallest P guaranteeing the global QUBO minimum satisfies sum(x) = K.

    Flipping bit i changes x^T Q x by at most B_i = |Q_ii| + 2 sum_{j!=i} |Q_ij|.
    An assignment d assets away from feasibility can gain at most |d| * max_i B_i
    in objective but pays P * d^2, so any P > max_i B_i makes every infeasible
    assignment strictly worse than some feasible one.
    """
    A = np.abs(Q_objective)
    return float((2 * A.sum(axis=1) - np.diag(A)).max())


def build_portfolio_qubo(mu, sigma, k: int, risk_aversion: float = 1.0,
                         penalty: float | None = None, penalty_margin: float = 1.1) -> QUBO:
    """Build the cardinality-constrained, equal-weight portfolio-selection QUBO.

    If `penalty` is None it is set to `penalty_margin` x the provable lower bound
    from `minimum_safe_penalty`. Larger penalties are still correct but
    flatten the objective landscape, which usually hurts QAOA.
    """
    labels = [str(label) for label in getattr(mu, "index", range(len(mu)))]
    m = np.asarray(mu, dtype=float)
    s = np.asarray(sigma, dtype=float)
    n = len(m)
    if not 0 < k <= n:
        raise ValueError(f"k must be in 1..{n}, got {k}")

    Q_objective = risk_aversion * s / k**2 - np.diag(m / k)
    if penalty is None:
        penalty = penalty_margin * minimum_safe_penalty(Q_objective)

    # P (sum x - K)^2 = P [ x^T 11^T x - 2K sum x + K^2 ]   (using x_i^2 = x_i)
    Q = Q_objective + penalty * (np.ones((n, n)) - 2 * k * np.eye(n))
    return QUBO(Q=Q, offset=penalty * k**2, labels=labels, k=k, penalty=penalty)
