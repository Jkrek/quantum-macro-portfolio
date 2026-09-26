# Quantum Macro Portfolio Optimizer

A hybrid quantum-classical research platform for macro-aware portfolio selection.
Core question: **when does QAOA find good portfolios, where does it struggle, and
how does it compare with classical solvers?**

## Setup

```bash
python3.13 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest

.venv/bin/python experiments/classical_vs_quantum.py   # 5 ETFs, K=2, all solvers
.venv/bin/python experiments/qaoa_depth.py             # depth x formulation sweep
.venv/bin/python experiments/noise_analysis.py         # hardware noise sweep
.venv/bin/python experiments/scaling_analysis.py       # 5 -> 12 assets
```

Market data comes from Yahoo Finance and macro data from FRED's public CSV
endpoint; neither needs an API key. Both are cached under `data/`.

## The core problem

Choose exactly K assets (held in equal weight) to minimize

    f(x) = λ (x/K)ᵀ Σ (x/K) − μᵀ (x/K) + P (Σᵢ xᵢ − K)²,     xᵢ ∈ {0, 1}

with λ the risk aversion and P a penalty enforcing "exactly K assets". Energies
read directly as *risk penalty − expected return* of the portfolio held. The
default P is 1.1× a provable bound (`minimum_safe_penalty`) that guarantees the
global optimum is feasible.

Pipeline: `QUBO → Ising (x = (1−z)/2) → Pauli-Z Hamiltonian → QAOA circuit → samples → portfolio`.

Three knobs are benchmarked against each other, because the naive formulation
is badly behaved (see findings):

| Knob | Options |
|---|---|
| Mixer | `x` (penalty enforces K) · `xy_ring` / `xy_complete` (Dicke state + XY mixer: exactly K by construction, no penalty) |
| Objective | `expectation` (mean sampled energy) · `cvar` (mean of the best α tail) |
| Init | `random` restarts · `interp` (solve p−1, interpolate into p) |

## Layout

```
src/qmp/
  config.py                     universe (16 ETFs), dates, paths
  data/market_data.py           price download + cache, returns
  data/macro_data.py            FRED series with publication lags, as-of snapshots
  features/features.py          macro + market features, no-look-ahead assembly
  evaluation/metrics.py         CAGR, vol, Sharpe, Sortino, drawdown, Calmar, rolling stats
  evaluation/solvers.py         approximation ratio, P(optimal), P(valid)
  optimization/markowitz.py     μ, Σ, mean-variance, min-var, max-Sharpe, frontier
  optimization/qubo.py          portfolio QUBO, safe penalty, enumeration helpers
  optimization/classical_solver.py  exact landscape, simulated annealing
  optimization/qaoa.py          hybrid loop: mixers, CVaR, INTERP, statevector/Aer/noise
  quantum/hamiltonian.py        QUBO → Ising → SparsePauliOp
  quantum/circuits.py           QAOA circuits, XY mixers, Dicke prep, gate/depth stats
  quantum/noise.py              depolarizing and thermal-relaxation noise models
experiments/                    classical_vs_quantum, qaoa_depth, noise_analysis, scaling_analysis
tests/                          102 tests; conventions checked exactly
results/                        figures, benchmark CSVs, run logs
```

## Findings

Universe SPY, QQQ, TLT, GLD, IWM (2010-01 → 2026-08), K=2, λ=2. Optimum is
**QQQ+GLD** (SPY+QQQ for λ ≤ 1, SPY+TLT for λ ≥ 10). Every figure below is
reproducible from `experiments/`.

**1. The formulation matters far more than the depth.** P(a single shot is the
optimal portfolio), averaged over 5 seeds:

| Formulation | p=1 | p=3 | p=6 |
|---|---|---|---|
| penalty + expectation (textbook) | 0.051 | 0.081 | 0.104 |
| penalty + CVaR | 0.072 | 0.145 | 0.229 |
| XY ring + CVaR | 0.295 | 0.290 | 0.331 |
| XY complete + CVaR | **0.409** | 0.335 | 0.316 |

Random guessing among valid portfolios is 0.100. The textbook version is *worse
than random* at p ≤ 4: minimizing mean energy against a penalty mostly teaches
the circuit to output exactly K assets, not to rank the portfolios. Enforcing
the constraint in the mixer instead spends the whole circuit on the finance and
beats random by 4× at depth 1 — where the penalty version needs p=6 and 6× the
two-qubit gates to merely match random.

**2. Depth barely helps, and past p=1 it hurts under noise.** With the XY mixer
the ideal-simulator quality is flat in p, while gate count grows linearly. Under
any noise the extra depth is pure cost: at a 0.5% two-qubit error rate,
P(optimal) is 0.26 at p=1 but 0.13 at p=4.

**3. "Hard" constraints are only hard on an ideal device.** The XY mixer
guarantees a valid K-asset portfolio — but only with noiseless gates. A
depolarizing error kicks the state out of the fixed-cardinality subspace, and
P(valid) falls from 1.00 to 0.71 at a 1% error rate and 0.37 at 5%. Thermal
relaxation shows the same effect through coherence time: at T1=20 µs, p=4 keeps
only 35% of shots valid.

**4. Classical optimization wins outright at every size we can simulate.**
Brute force solves 12 assets exactly in 1 ms; QAOA takes ~4 s to return a
distribution whose single-shot success rate has decayed to 0.036. QAOA's rate
does stay ~7× above random guessing across the whole 5→12 range, and it beats
simulated annealing per sample (0.036 vs 0.016 at n=12, where SA's best-of-64
reads found the optimum in only 67% of runs) — but "better than the classical
heuristic per sample" is not the same as useful while exact enumeration is this
cheap.

The honest summary: on problems small enough to simulate, quantum optimization
loses to brute force by orders of magnitude. The research value is in *which
formulation choices matter* — and there the gap between the textbook encoding
and a constraint-aware one is 8×, which is larger than anything depth buys.

![depth](results/figures/qaoa_depth.png)
![noise](results/figures/noise_analysis.png)
![scaling](results/figures/scaling_analysis.png)

## Avoiding look-ahead bias

Macro data is the easiest way to build a backtest that could never have been
traded. August CPI is stamped `2026-08-01` on FRED but is not published until
mid-September. Every series therefore carries a `release_lag_days`, and
`available_at` re-indexes observations by when they could first have been read;
`as_of` forward-fills only from there. Rolling z-scores use trailing windows for
the same reason. Tests assert the property directly rather than trusting it.

Remaining gap: FRED serves *revised* values. GDP and payrolls are revised
substantially after first release, so a fully honest backtest needs real-time
vintages from ALFRED — which is the one piece here that requires an API key.

## Roadmap

- [x] V0.1 Classical foundation (returns, risk, covariance, Markowitz, frontier)
- [x] V0.2 Binary portfolio optimization (QUBO, safe penalty, exact + annealing)
- [x] V0.3 QAOA in Qiskit, compared with the exact optimum
- [x] V0.4 Quantum benchmarking (XY mixers, CVaR, INTERP, noise models, depth/scaling sweeps)
- [x] V0.5 Macro data pipeline (FRED, release lags, feature engineering)
- [ ] V0.6 Regime detection (HMM over macro features)
- [ ] V0.7 ML expected-return forecasting (replace historical-mean μ)
- [ ] V0.8 Macro-aware quantum portfolio
- [ ] V0.9 Walk-forward backtesting with transaction costs
- [ ] V1.0 Research version

Known next steps on the quantum side: warm-started QAOA from the Markowitz
relaxation, the linear-depth Bärtschi–Eidenbenz Dicke preparation (the exact
state preparation used here is a simulator convenience), and error mitigation
to test whether P(valid) can be recovered under realistic noise.
