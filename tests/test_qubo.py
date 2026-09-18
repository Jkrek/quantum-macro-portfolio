import itertools

import numpy as np
import pytest

from qmp.optimization.classical_solver import brute_force, enumerate_landscape, simulated_annealing
from qmp.optimization.qubo import all_bitstrings, build_portfolio_qubo
from qmp.quantum.hamiltonian import bits_to_spins, ising_to_pauli, qubo_to_ising


def random_problem(n, seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n)) * 0.2
    sigma = A @ A.T + np.eye(n) * 0.01
    mu = rng.normal(0.08, 0.05, size=n)
    return mu, sigma


def direct_objective(x, mu, sigma, k, lam, P):
    w = np.asarray(x) / k
    return lam * w @ sigma @ w - mu @ w + P * (np.sum(x) - k) ** 2


@pytest.mark.parametrize("seed", range(5))
def test_qubo_matches_direct_formula(seed):
    mu, sigma = random_problem(5, seed)
    q = build_portfolio_qubo(mu, sigma, k=2, risk_aversion=3.0)
    for x in all_bitstrings(5):
        assert q.evaluate(x) == pytest.approx(direct_objective(x, mu, sigma, 2, 3.0, q.penalty))


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("k", [1, 2, 3])
def test_default_penalty_makes_optimum_feasible(seed, k):
    mu, sigma = random_problem(6, seed)
    q = build_portfolio_qubo(mu, sigma, k=k, risk_aversion=float(seed % 5))
    best = brute_force(q)
    assert best.x.sum() == k

    # ...and it equals the best of the C(n, k) feasible portfolios.
    feasible_best = min(
        direct_objective(np.isin(range(6), combo).astype(int), mu, sigma, k, seed % 5, 0.0)
        for combo in itertools.combinations(range(6), k)
    )
    assert best.energy == pytest.approx(feasible_best)


def test_ising_energy_equals_qubo_energy():
    mu, sigma = random_problem(5, 0)
    q = build_portfolio_qubo(mu, sigma, k=2, risk_aversion=2.0)
    ising = qubo_to_ising(q)
    X = all_bitstrings(5)
    np.testing.assert_allclose(ising.evaluate(bits_to_spins(X)), q.evaluate(X))


def test_pauli_hamiltonian_diagonal_matches_qiskit_bit_order():
    mu, sigma = random_problem(4, 1)
    q = build_portfolio_qubo(mu, sigma, k=2, risk_aversion=2.0)
    H = ising_to_pauli(qubo_to_ising(q)).to_matrix()
    np.testing.assert_allclose(H, np.diag(np.diag(H)), atol=1e-12)
    np.testing.assert_allclose(np.diag(H).real, q.evaluate(all_bitstrings(4)))


def test_simulated_annealing_finds_optimum():
    mu, sigma = random_problem(8, 3)
    q = build_portfolio_qubo(mu, sigma, k=3, risk_aversion=2.0)
    sa = simulated_annealing(q, seed=0)
    assert sa.energy == pytest.approx(brute_force(q).energy)


def test_landscape_feasibility_count():
    mu, sigma = random_problem(5, 0)
    land = enumerate_landscape(build_portfolio_qubo(mu, sigma, k=2))
    assert land.feasible.sum() == 10  # C(5, 2)
