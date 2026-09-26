"""The XY mixer's whole value is that it cannot leave the k-asset subspace.
These tests check that claim at the statevector level, not just via outcomes.
"""

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from qmp.optimization.qaoa import cvar, run_qaoa
from qmp.optimization.qubo import all_bitstrings, build_portfolio_qubo, feasible_bitstrings
from qmp.quantum.circuits import (
    dicke_statevector,
    initial_statevector,
    mixer_edges,
    qaoa_circuit,
)
from qmp.quantum.hamiltonian import qubo_to_ising


@pytest.fixture
def qubo():
    mu = np.array([0.12, 0.15, 0.04, 0.07, 0.10])
    rng = np.random.default_rng(0)
    A = rng.normal(size=(5, 5)) * 0.1
    sigma = A @ A.T + np.eye(5) * 0.02
    return build_portfolio_qubo(mu, sigma, k=2, risk_aversion=2.0)


def test_dicke_state_is_uniform_over_feasible():
    vector = dicke_statevector(5, 2)
    feasible = feasible_bitstrings(5, 2)
    assert np.count_nonzero(vector) == len(feasible) == 10
    np.testing.assert_allclose(vector[feasible], 1 / np.sqrt(10))
    assert vector @ vector == pytest.approx(1.0)


def test_ring_edges_cover_every_qubit_once():
    edges = mixer_edges(6, "xy_ring")
    assert len(edges) == 6
    assert sorted(set(edges)) == sorted({(i, (i + 1) % 6) for i in range(6)})
    assert len(mixer_edges(6, "xy_complete")) == 15


@pytest.mark.parametrize("mixer", ["xy_ring", "xy_complete"])
def test_xy_mixer_preserves_cardinality(qubo, mixer):
    ising = qubo_to_ising(qubo.objective_qubo())
    circuit, gammas, betas = qaoa_circuit(ising, 3, mixer, qubo.k, include_prep=True)
    theta = [0.7, 1.3, 0.2, 0.4, 0.9, 1.1]
    probs = Statevector(circuit.assign_parameters(dict(zip([*gammas, *betas], theta)))).probabilities()
    infeasible = all_bitstrings(qubo.n).sum(axis=1) != qubo.k
    assert probs[infeasible].sum() == pytest.approx(0.0, abs=1e-12)


def test_prep_free_circuit_matches_prepared_circuit(qubo):
    """run_qaoa applies the fixed initial state itself; that must be equivalent."""
    ising = qubo_to_ising(qubo.objective_qubo())
    theta = [0.6, 0.35]
    with_prep, g1, b1 = qaoa_circuit(ising, 1, "xy_ring", qubo.k, include_prep=True)
    without, g2, b2 = qaoa_circuit(ising, 1, "xy_ring", qubo.k, include_prep=False)
    a = Statevector(with_prep.assign_parameters(dict(zip([*g1, *b1], theta)))).probabilities()
    init = Statevector(initial_statevector(qubo.n, "xy_ring", qubo.k))
    b = init.evolve(without.assign_parameters(dict(zip([*g2, *b2], theta)))).probabilities()
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_xy_qaoa_only_ever_returns_valid_portfolios(qubo):
    result = run_qaoa(qubo, p=2, mixer="xy_ring", n_restarts=2, maxiter=100, seed=3)
    assert result.x.sum() == qubo.k
    assert result.most_likely_x.sum() == qubo.k
    feasible = all_bitstrings(qubo.n).sum(axis=1) == qubo.k
    assert result.probabilities[~feasible].sum() == pytest.approx(0.0, abs=1e-10)


def test_cvar_picks_out_the_good_tail():
    energies = np.array([-3.0, -1.0, 0.0, 5.0])
    probabilities = np.array([0.1, 0.2, 0.3, 0.4])
    assert cvar(probabilities, energies, 1.0) == pytest.approx(probabilities @ energies)
    assert cvar(probabilities, energies, 0.1) == pytest.approx(-3.0)
    # alpha = 0.3 -> all of the -3.0 state and half of the -1.0 state
    assert cvar(probabilities, energies, 0.3) == pytest.approx((0.1 * -3 + 0.2 * -1) / 0.3)
    assert cvar(probabilities, energies, 0.5) < probabilities @ energies


def test_cvar_objective_runs_and_stays_finite(qubo):
    result = run_qaoa(qubo, p=1, objective="cvar", cvar_alpha=0.2, n_restarts=2,
                      maxiter=100, seed=1)
    assert np.isfinite(result.objective_value)
    assert result.objective_value <= result.expected_energy + 1e-9


def test_interp_init_improves_monotonically(qubo):
    result = run_qaoa(qubo, p=3, init="interp", n_restarts=3, maxiter=200, seed=5)
    depths = [d for d, _ in result.history]
    values = [v for _, v in result.history]
    assert depths == [1, 2, 3]
    assert values == sorted(values, reverse=True)  # deeper is never worse
