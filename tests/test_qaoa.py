import numpy as np
import pytest
from qiskit.quantum_info import Statevector
from scipy.linalg import expm

from qmp.evaluation.solvers import distribution_quality
from qmp.optimization.classical_solver import enumerate_landscape
from qmp.optimization.qaoa import run_qaoa
from qmp.optimization.qubo import all_bitstrings, build_portfolio_qubo
from qmp.quantum.circuits import qaoa_circuit
from qmp.quantum.hamiltonian import ising_to_pauli, qubo_to_ising


@pytest.fixture
def qubo():
    mu = np.array([0.12, 0.15, 0.04, 0.07])
    sigma = np.array([[0.030, 0.035, -0.010, 0.002],
                      [0.035, 0.050, -0.012, 0.001],
                      [-0.010, -0.012, 0.020, 0.004],
                      [0.002, 0.001, 0.004, 0.025]])
    return build_portfolio_qubo(mu, sigma, k=2, risk_aversion=2.0)


def test_circuit_matches_matrix_exponentials(qubo):
    """The gate-level circuit equals prod exp(-i b X) exp(-i g H_C) |+>."""
    ising = qubo_to_ising(qubo)
    n, p = qubo.n, 2
    circuit, gammas, betas = qaoa_circuit(ising, p, measure=False)
    theta = [0.4, 0.9, 0.3, 0.7]
    psi_circuit = Statevector(circuit.assign_parameters(dict(zip([*gammas, *betas], theta)))).data

    H_C = ising_to_pauli(ising, include_offset=False).to_matrix()
    X = np.array([[0, 1], [1, 0]])
    H_M = sum(np.kron(np.kron(np.eye(2**(n - 1 - i)), X), np.eye(2**i)) for i in range(n))
    psi = np.full(2**n, 2**(-n / 2), dtype=complex)
    for g, b in zip(theta[:p], theta[p:]):
        psi = expm(-1j * b * H_M) @ expm(-1j * g * H_C) @ psi

    assert abs(np.vdot(psi, psi_circuit)) == pytest.approx(1.0)


def test_statevector_expectation_matches_pauli_expectation(qubo):
    ising = qubo_to_ising(qubo)
    circuit, gammas, betas = qaoa_circuit(ising, 1, measure=False)
    sv = Statevector(circuit.assign_parameters(dict(zip([*gammas, *betas], [0.5, 0.3]))))
    via_bits = sv.probabilities() @ qubo.evaluate(all_bitstrings(qubo.n))
    via_operator = sv.expectation_value(ising_to_pauli(ising)).real
    assert via_bits == pytest.approx(via_operator)


def test_qaoa_beats_uniform_sampling(qubo):
    # gamma = 0 reproduces uniform sampling, so a working optimizer must do at
    # least that well on expected energy, and should concentrate on feasible states.
    land = enumerate_landscape(qubo)
    uniform = distribution_quality(np.full(2**qubo.n, 2.0**-qubo.n), land)
    result = run_qaoa(qubo, p=2, n_restarts=3, seed=7)
    quality = distribution_quality(result.probabilities, land)
    assert quality["expected_energy"] < uniform["expected_energy"]
    assert quality["p_feasible"] > uniform["p_feasible"]
    assert result.energy == pytest.approx(land.e_min)


def test_shot_mode_runs(qubo):
    result = run_qaoa(qubo, p=1, shots=512, n_restarts=1, maxiter=40, seed=0)
    assert result.probabilities.sum() == pytest.approx(1.0)
    assert result.mode == "shots"


def test_feasible_only_metrics_condition_on_valid_portfolios(qubo):
    """Scoring an XY run against the full range would flatter it for free."""
    land = enumerate_landscape(qubo)
    probs = np.zeros(2**qubo.n)
    feasible = np.flatnonzero(land.feasible)
    worst_feasible = feasible[np.argmax(land.energies[feasible])]
    best = int(np.argmin(land.energies))
    probs[worst_feasible] = probs[best] = 0.5

    full = distribution_quality(probs, land)
    conditioned = distribution_quality(probs, land, feasible_only=True)
    assert full["p_feasible"] == pytest.approx(1.0)
    assert conditioned["expected_energy"] == pytest.approx(full["expected_energy"])
    # Same energy, harsher yardstick: the feasible-only range is narrower.
    assert conditioned["expected_approx_ratio"] < full["expected_approx_ratio"]
    assert conditioned["expected_approx_ratio"] == pytest.approx(0.5)


def test_feasible_only_handles_all_infeasible_distribution(qubo):
    land = enumerate_landscape(qubo)
    probs = np.where(land.feasible, 0.0, 1.0)
    probs /= probs.sum()
    quality = distribution_quality(probs, land, feasible_only=True)
    assert quality["p_feasible"] == 0.0
    assert quality["expected_approx_ratio"] == 0.0
