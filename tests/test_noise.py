import numpy as np
import pytest

from qmp.evaluation.solvers import distribution_quality
from qmp.optimization.classical_solver import enumerate_landscape
from qmp.optimization.qaoa import run_qaoa
from qmp.optimization.qubo import build_portfolio_qubo
from qmp.quantum.noise import depolarizing_noise_model, thermal_noise_model


@pytest.fixture
def qubo():
    mu = np.array([0.12, 0.15, 0.04, 0.07])
    sigma = np.array([[0.030, 0.035, -0.010, 0.002],
                      [0.035, 0.050, -0.012, 0.001],
                      [-0.010, -0.012, 0.020, 0.004],
                      [0.002, 0.001, 0.004, 0.025]])
    return build_portfolio_qubo(mu, sigma, k=2, risk_aversion=2.0)


def test_thermal_model_rejects_impossible_coherence_times():
    with pytest.raises(ValueError, match="T2"):
        thermal_noise_model(t1_us=50, t2_us=200)


def test_noise_models_carry_gate_and_readout_errors():
    model = depolarizing_noise_model(two_qubit_error=0.02, readout_error=0.03)
    assert "cx" in model.noise_instructions
    assert "measure" in model.noise_instructions
    assert "cx" in thermal_noise_model().noise_instructions


def test_heavy_noise_degrades_solution_quality(qubo):
    """The headline V0.4 claim: enough gate noise erases QAOA's advantage."""
    landscape = enumerate_landscape(qubo)
    clean = run_qaoa(qubo, p=2, shots=2048, n_restarts=1, maxiter=60, seed=0)
    noisy = run_qaoa(qubo, p=2, shots=2048, n_restarts=1, maxiter=60, seed=0,
                     noise_model=depolarizing_noise_model(two_qubit_error=0.2, readout_error=0.1))
    assert noisy.mode == "noisy_shots"
    clean_q = distribution_quality(clean.probabilities, landscape)
    noisy_q = distribution_quality(noisy.probabilities, landscape)
    assert noisy_q["expected_approx_ratio"] < clean_q["expected_approx_ratio"]
