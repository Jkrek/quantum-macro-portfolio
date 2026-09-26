"""Hybrid QAOA loop: a classical optimizer tunes (gamma, beta) of a quantum
circuit so that the measured bitstrings are good portfolios.

Three axes, all benchmarked in experiments/:

mixer      "x" explores every assignment and needs a cardinality penalty;
           "xy_ring"/"xy_complete" start from a Dicke state and never leave the
           exactly-k subspace, so the penalty is dropped entirely.
objective  "expectation" minimizes the mean sampled energy; "cvar" minimizes the
           mean of the best `cvar_alpha` tail. Since only the best measurement
           is actually traded, CVaR stops the optimizer from spending circuit
           capacity on the bulk of the distribution.
init       "random" restarts; "interp" solves p = 1, 2, ... and linearly
           interpolates each solution into the next depth's starting point,
           which avoids the poor local optima random starts hit at high p.

Execution modes: exact statevector (ideal), or AerSimulator with `shots` and an
optional noise model.
"""

import time
from dataclasses import dataclass, field

import numpy as np
from qiskit import transpile
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize

from qmp.optimization.qubo import QUBO, all_bitstrings
from qmp.quantum.circuits import circuit_stats, initial_statevector, qaoa_circuit
from qmp.quantum.hamiltonian import qubo_to_ising


@dataclass
class QAOAResult:
    p: int
    mixer: str
    objective: str
    gammas: np.ndarray
    betas: np.ndarray
    probabilities: np.ndarray        # final distribution over 2^n bitstrings (little-endian)
    expected_energy: float
    objective_value: float           # value actually minimized (expectation or CVaR)
    x: np.ndarray                    # lowest-energy bitstring among the final samples
    energy: float
    most_likely_x: np.ndarray
    n_function_evals: int
    runtime_s: float
    mode: str
    circuit_stats: dict
    history: list = field(default_factory=list)   # (p, objective value) per depth for init="interp"


def cvar(probabilities: np.ndarray, energies: np.ndarray, alpha: float) -> float:
    """Mean energy of the best alpha-fraction of the distribution.

    alpha >= 1 gives the plain expectation. The state straddling the alpha
    boundary is included with a trimmed weight, so the result is continuous in
    the parameters (important: COBYLA needs a smooth objective).
    """
    if alpha >= 1.0:
        return float(probabilities @ energies)
    order = np.argsort(energies)
    p_sorted, e_sorted = probabilities[order], energies[order]
    cumulative = np.cumsum(p_sorted)
    cutoff = int(np.searchsorted(cumulative, alpha))
    cutoff = min(cutoff, len(p_sorted) - 1)
    weights = p_sorted[: cutoff + 1].copy()
    weights[-1] -= cumulative[cutoff] - alpha
    total = weights.sum()
    return float(weights @ e_sorted[: cutoff + 1] / total) if total > 0 else float(e_sorted[0])


def _probability_fn(qubo: QUBO, p: int, mixer: str, shots, noise_model, rng):
    """Build f(theta) -> probability vector over all 2^n bitstrings."""
    # A constraint-preserving mixer stays inside the feasible subspace, where the
    # penalty contributes nothing, so drop it from the cost Hamiltonian.
    cost = qubo.objective_qubo() if mixer != "x" else qubo
    ising = qubo_to_ising(cost)
    # Rescaling leaves the ground state unchanged but keeps useful gammas O(1).
    ising = ising.scaled(1.0 / ising.max_abs_coefficient)
    n = qubo.n

    if shots is None and noise_model is None:
        circuit, gammas, betas = qaoa_circuit(ising, p, mixer, qubo.k, include_prep=False)
        params = [*gammas, *betas]
        init = Statevector(initial_statevector(n, mixer, qubo.k))

        def probabilities(theta):
            bound = circuit.assign_parameters(dict(zip(params, theta)))
            return init.evolve(bound).probabilities()

        return probabilities, circuit, "statevector"

    from qiskit_aer import AerSimulator

    shots = shots or 1024
    circuit, gammas, betas = qaoa_circuit(ising, p, mixer, qubo.k,
                                          include_prep=True, measure=True)
    params = [*gammas, *betas]
    simulator = AerSimulator(noise_model=noise_model)
    compiled = transpile(circuit, simulator, optimization_level=1)

    def probabilities(theta):
        bound = compiled.assign_parameters(dict(zip(params, theta)))
        seed = int(rng.integers(2**31))
        counts = simulator.run(bound, shots=shots, seed_simulator=seed).result().get_counts()
        probs = np.zeros(2**n)
        for key, count in counts.items():
            probs[int(key.replace(" ", ""), 2)] = count / shots
        return probs

    return probabilities, circuit, "noisy_shots" if noise_model is not None else "shots"


def sample_distribution(qubo: QUBO, gammas, betas, mixer: str = "x",
                        shots: int | None = None, noise_model=None,
                        seed: int | None = None) -> np.ndarray:
    """Run one fixed set of angles and return the output distribution.

    Used to take parameters trained on an ideal simulator and execute them
    under noise — which is how variational parameters are normally deployed,
    and which isolates noise's effect on the *output* from its effect on the
    classical optimization loop.
    """
    rng = np.random.default_rng(seed)
    p = len(gammas)
    probabilities, _, _ = _probability_fn(qubo, p, mixer, shots, noise_model, rng)
    return probabilities(np.concatenate([np.asarray(gammas), np.asarray(betas)]))


def _interpolate(values: np.ndarray, new_p: int) -> np.ndarray:
    """Stretch p optimized angles onto a p+1-layer schedule (the INTERP heuristic)."""
    old_p = len(values)
    x_old = (np.arange(old_p) + 0.5) / old_p
    x_new = (np.arange(new_p) + 0.5) / new_p
    return np.interp(x_new, x_old, values)


def run_qaoa(qubo: QUBO, p: int = 1, mixer: str = "x", objective: str = "expectation",
             cvar_alpha: float = 0.25, shots: int | None = None, noise_model=None,
             n_restarts: int = 5, maxiter: int = 1000, init: str = "random",
             final_shots: int = 1024, seed: int | None = None) -> QAOAResult:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    energies = qubo.evaluate(all_bitstrings(qubo.n))
    n_evals = 0

    def make_objective(probabilities):
        def value(theta):
            nonlocal n_evals
            n_evals += 1
            probs = probabilities(theta)
            if objective == "expectation":
                return float(probs @ energies)
            if objective == "cvar":
                return cvar(probs, energies, cvar_alpha)
            raise ValueError(f"unknown objective {objective!r}")
        return value

    def solve(depth, starts):
        probabilities, circuit, mode = _probability_fn(qubo, depth, mixer, shots, noise_model, rng)
        value = make_objective(probabilities)
        best = None
        for theta0 in starts:
            res = minimize(value, theta0, method="COBYLA", options={"maxiter": maxiter})
            if best is None or res.fun < best.fun:
                best = res
        return best, probabilities, circuit, mode

    history = []
    if init == "interp":
        # Solve depth 1 from random restarts, then walk up one layer at a time.
        best, probabilities, circuit, mode = solve(
            1, [np.concatenate([rng.uniform(0, np.pi, 1), rng.uniform(0, np.pi / 2, 1)])
                for _ in range(n_restarts)])
        history.append((1, float(best.fun)))
        for depth in range(2, p + 1):
            warm = np.concatenate([_interpolate(best.x[: depth - 1], depth),
                                   _interpolate(best.x[depth - 1:], depth)])
            random_start = np.concatenate([rng.uniform(0, np.pi, depth),
                                           rng.uniform(0, np.pi / 2, depth)])
            best, probabilities, circuit, mode = solve(depth, [warm, random_start])
            history.append((depth, float(best.fun)))
    elif init == "random":
        starts = [np.concatenate([rng.uniform(0, np.pi, p), rng.uniform(0, np.pi / 2, p)])
                  for _ in range(n_restarts)]
        best, probabilities, circuit, mode = solve(p, starts)
        history.append((p, float(best.fun)))
    else:
        raise ValueError(f"unknown init {init!r}; expected 'random' or 'interp'")

    probs = probabilities(best.x)
    samples = rng.choice(len(probs), size=final_shots, p=probs / probs.sum())
    best_idx = samples[np.argmin(energies[samples])]
    bits = all_bitstrings(qubo.n)

    return QAOAResult(
        p=p, mixer=mixer, objective=objective,
        gammas=best.x[:p], betas=best.x[p:],
        probabilities=probs,
        expected_energy=float(probs @ energies),
        objective_value=float(best.fun),
        x=bits[best_idx],
        energy=float(energies[best_idx]),
        most_likely_x=bits[int(np.argmax(probs))],
        n_function_evals=n_evals,
        runtime_s=time.perf_counter() - t0,
        mode=mode,
        circuit_stats=circuit_stats(circuit),
        history=history,
    )
