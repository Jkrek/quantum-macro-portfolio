"""Solution-quality metrics for comparing QUBO solvers against the exact optimum.

`feasible_only` matters when comparing mixers. A constraint-preserving (XY)
mixer never produces an invalid portfolio, so scoring it against a range that
includes the heavily-penalized invalid assignments would flatter it for free.
With feasible_only=True the score is computed over valid portfolios alone:
"given that a valid portfolio came out, how good is it?"
"""

import numpy as np

from qmp.optimization.classical_solver import ExactLandscape


def _range(landscape: ExactLandscape, feasible_only: bool) -> tuple[float, float]:
    energies = landscape.energies[landscape.feasible] if feasible_only else landscape.energies
    return float(energies.min()), float(energies.max())


def approximation_ratio(energy: float, landscape: ExactLandscape,
                        feasible_only: bool = False) -> float:
    """1.0 = optimal, 0.0 = worst possible assignment.

    (E_max - E) / (E_max - E_min). The usual E / E_min ratio is meaningless
    here because QUBO energies can have either sign.
    """
    e_min, e_max = _range(landscape, feasible_only)
    span = e_max - e_min
    return float((e_max - energy) / span) if span > 0 else 1.0


def distribution_quality(probabilities: np.ndarray, landscape: ExactLandscape,
                         feasible_only: bool = False) -> dict:
    """Quality of a sampling distribution over all 2^n bitstrings."""
    probabilities = np.asarray(probabilities)
    p_feasible = float(probabilities[landscape.feasible].sum())

    if feasible_only:
        if p_feasible <= 0:
            return {"p_optimal": 0.0, "p_feasible": 0.0,
                    "expected_energy": float("nan"), "expected_approx_ratio": 0.0}
        # Condition on getting a valid portfolio at all.
        weights = np.where(landscape.feasible, probabilities, 0.0) / p_feasible
        expected = float(weights @ landscape.energies)
    else:
        expected = float(probabilities @ landscape.energies)

    return {
        "p_optimal": float(probabilities[landscape.optimal_mask()].sum()),
        "p_feasible": p_feasible,
        "expected_energy": expected,
        "expected_approx_ratio": approximation_ratio(expected, landscape, feasible_only),
    }
