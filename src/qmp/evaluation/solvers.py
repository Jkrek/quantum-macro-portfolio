"""Solution-quality metrics for comparing QUBO solvers against the exact optimum."""

import numpy as np

from qmp.optimization.classical_solver import ExactLandscape


def approximation_ratio(energy: float, landscape: ExactLandscape) -> float:
    """1.0 = optimal, 0.0 = worst possible assignment.

    (E_max - E) / (E_max - E_min). The usual E / E_min ratio is meaningless
    here because QUBO energies can have either sign.
    """
    span = landscape.e_max - landscape.e_min
    return float((landscape.e_max - energy) / span) if span > 0 else 1.0


def distribution_quality(probabilities: np.ndarray, landscape: ExactLandscape) -> dict:
    """Quality of a sampling distribution over all 2^n bitstrings."""
    probabilities = np.asarray(probabilities)
    expected = float(probabilities @ landscape.energies)
    return {
        "p_optimal": float(probabilities[landscape.optimal_mask()].sum()),
        "p_feasible": float(probabilities[landscape.feasible].sum()),
        "expected_energy": expected,
        "expected_approx_ratio": approximation_ratio(expected, landscape),
    }
