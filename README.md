# Quantum Macro Portfolio Optimizer

A hybrid quantum-classical research platform for macro-aware portfolio selection.
Core question: **when does QAOA find good portfolios, where does it struggle, and
how does it compare with classical solvers?**

## Setup

```bash
python3.13 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
.venv/bin/python experiments/classical_vs_quantum.py
```

## The core problem

Choose exactly K assets (held in equal weight) to minimize

    f(x) = λ (x/K)ᵀ Σ (x/K) − μᵀ (x/K) + P (Σᵢ xᵢ − K)²,     xᵢ ∈ {0, 1}

This is the spec's objective with λ rescaled by 1/K, so energies read directly as
*risk penalty − expected return* of the portfolio actually held. The default
penalty P is 1.1× a provable bound (`minimum_safe_penalty`) that guarantees the
global optimum satisfies the cardinality constraint.

Pipeline: `QUBO → Ising (x = (1−z)/2) → Pauli-Z Hamiltonian → QAOA circuit → samples → portfolio`.

## Layout

```
src/qmp/
  config.py                     universe, dates, paths
  data/market_data.py           yfinance download + CSV cache, returns
  evaluation/metrics.py         CAGR, vol, Sharpe, Sortino, drawdown, Calmar, rolling stats
  evaluation/solvers.py         approximation ratio, P(optimal), P(feasible)
  optimization/markowitz.py     μ, Σ, mean-variance, min-var, max-Sharpe, frontier
  optimization/qubo.py          portfolio QUBO, safe penalty, bitstring enumeration
  optimization/classical_solver.py  brute force (exact landscape), simulated annealing
  optimization/qaoa.py          hybrid loop; statevector or Aer shots (+ noise model hook)
  quantum/hamiltonian.py        QUBO → Ising → SparsePauliOp
  quantum/circuits.py           explicit QAOA circuit, gate/depth stats
experiments/classical_vs_quantum.py   first milestone end to end
tests/                          conventions checked exactly (QUBO ≡ Ising ≡ Pauli ≡ circuit)
results/                        figures, benchmark CSVs, portfolios
```

## Roadmap

- [x] V0.1 Classical portfolio foundation (returns, risk, covariance, Markowitz, frontier)
- [x] V0.2 Binary portfolio optimization (QUBO, safe penalty, brute force, simulated annealing)
- [x] V0.3 QAOA in Qiskit, compared with the exact optimum
- [ ] V0.4 Quantum benchmarking: noise models, depth sweep, shot budgets, scaling (plumbing exists: `run_qaoa(shots=..., noise_model=...)`)
- [ ] V0.5 Macro data (FRED)
- [ ] V0.6 Regime detection (HMM)
- [ ] V0.7 ML expected-return forecasting
- [ ] V0.8 Macro-aware quantum portfolio
- [ ] V0.9 Walk-forward backtesting with transaction costs
- [ ] V1.0 Research version

## First findings (SPY, QQQ, TLT, GLD, IWM; 2010-01 → 2026-08; K=2, λ=2)

- Optimum: **QQQ+GLD** (moves to SPY+QQQ for λ ≤ 1 and to SPY+TLT for λ ≥ 10).
- Every solver's *best sample* finds the optimum. Distribution quality is the
  real differentiator: QAOA puts 6–8% of shots on the optimum (uniform = 3.1%).
  P(feasible) rises with depth, 0.65 → 0.74 → 0.82 for p = 1 → 3.
- Minimizing *expected* energy mostly teaches QAOA to satisfy the constraint.
  The penalty (P ≈ 0.17) dwarfs the gaps between feasible portfolios (≈ 0.004–0.07),
  so at p = 3 the most-likely output is a *worse* feasible portfolio.
- Simulated annealing has the same issue: each feasible portfolio is a local
  minimum under single-bit flips, so only 28% of reads reach the optimum.

These point directly at the V0.4 experiments: penalty size, CVaR objectives,
constraint-preserving (XY) mixers, and depth vs. noise.
