"""Hybrid QAOA loop: a classical optimizer tunes (gamma, beta) of a quantum circuit
to minimize the expected QUBO energy of the measured bitstrings.

Two execution modes:
  * shots=None, noise_model=None -> exact statevector probabilities (ideal, no
    sampling noise). Final solutions are still drawn as `final_shots` samples.
  * otherwise -> AerSimulator with `shots` measurements per evaluation and an
    optional Qiskit Aer noise model.
"""

import time
from dataclasses import dataclass

import numpy as np
from qiskit import transpile
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize

from qmp.optimization.qubo import QUBO, all_bitstrings
from qmp.quantum.circuits import circuit_stats, qaoa_circuit
from qmp.quantum.hamiltonian import qubo_to_ising


@dataclass
class QAOAResult:
    p: int
    gammas: np.ndarray
    betas: np.ndarray
    probabilities: np.ndarray        # final distribution over 2^n bitstrings (little-endian index)
    expected_energy: float
    x: np.ndarray                    # lowest-energy bitstring among the final samples
    energy: float
    most_likely_x: np.ndarray
    n_function_evals: int
    runtime_s: float
    mode: str
    circuit_stats: dict


def _probability_fn(qubo: QUBO, p: int, shots, noise_model, rng):
    """Build f(theta) -> probability vector over all 2^n bitstrings."""
    ising = qubo_to_ising(qubo)
    # Rescaling the Hamiltonian leaves its ground state unchanged but keeps
    # useful gamma values in a predictable O(1) range.
    ising = ising.scaled(1.0 / ising.max_abs_coefficient)
    n = qubo.n

    if shots is None and noise_model is None:
        circuit, gammas, betas = qaoa_circuit(ising, p, measure=False)
        params = [*gammas, *betas]

        def probabilities(theta):
            bound = circuit.assign_parameters(dict(zip(params, theta)))
            return Statevector(bound).probabilities()

        return probabilities, circuit, "statevector"

    from qiskit_aer import AerSimulator

    shots = shots or 1024
    circuit, gammas, betas = qaoa_circuit(ising, p, measure=True)
    params = [*gammas, *betas]
    simulator = AerSimulator(noise_model=noise_model)
    compiled = transpile(circuit, simulator)

    def probabilities(theta):
        bound = compiled.assign_parameters(dict(zip(params, theta)))
        seed = int(rng.integers(2**31))
        counts = simulator.run(bound, shots=shots, seed_simulator=seed).result().get_counts()
        probs = np.zeros(2**n)
        for key, c in counts.items():
            probs[int(key.replace(" ", ""), 2)] = c / shots
        return probs

    return probabilities, circuit, "noisy_shots" if noise_model is not None else "shots"


def run_qaoa(qubo: QUBO, p: int = 1, shots: int | None = None, noise_model=None,
             n_restarts: int = 5, maxiter: int = 1000, final_shots: int = 1024,
             seed: int | None = None) -> QAOAResult:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    probabilities, circuit, mode = _probability_fn(qubo, p, shots, noise_model, rng)
    energies = qubo.evaluate(all_bitstrings(qubo.n))

    n_evals = 0

    def expected_energy(theta):
        nonlocal n_evals
        n_evals += 1
        return float(probabilities(theta) @ energies)

    best = None
    for _ in range(n_restarts):
        theta0 = np.concatenate([rng.uniform(0, np.pi, p), rng.uniform(0, np.pi / 2, p)])
        res = minimize(expected_energy, theta0, method="COBYLA", options={"maxiter": maxiter})
        if best is None or res.fun < best.fun:
            best = res

    probs = probabilities(best.x)
    samples = rng.choice(len(probs), size=final_shots, p=probs / probs.sum())
    best_idx = samples[np.argmin(energies[samples])]
    bits = all_bitstrings(qubo.n)

    return QAOAResult(
        p=p,
        gammas=best.x[:p],
        betas=best.x[p:],
        probabilities=probs,
        expected_energy=float(probs @ energies),
        x=bits[best_idx],
        energy=float(energies[best_idx]),
        most_likely_x=bits[int(np.argmax(probs))],
        n_function_evals=n_evals,
        runtime_s=time.perf_counter() - t0,
        mode=mode,
        circuit_stats=circuit_stats(circuit),
    )
