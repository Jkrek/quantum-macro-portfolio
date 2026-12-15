# Quantum Macro Portfolio Optimizer

[![tests](https://github.com/Jkrek/quantum-macro-portfolio/actions/workflows/tests.yml/badge.svg)](https://github.com/Jkrek/quantum-macro-portfolio/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-3776AB?logo=python&logoColor=white)
![Qiskit](https://img.shields.io/badge/Qiskit-2.x-6929C4?logo=qiskit&logoColor=white)

**Reads the economy, detects the macro regime, and picks a portfolio — then asks
whether a quantum algorithm (QAOA) does the picking better than classical
optimization.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/hero_dark.png">
  <img alt="Constraint-aware QAOA finds the optimal portfolio 8x more often than textbook QAOA" src="results/figures/hero_light.png">
</picture>

## At a glance

- **Goal:** build a hybrid quantum-classical portfolio optimizer that adapts to the
  economic regime, and measure honestly where quantum optimization helps and
  where it doesn't.
- **Built:** macro data pipeline (FRED) → regime detection (hidden Markov model) →
  regime-aware expected returns and risk → portfolio selection as a QUBO →
  solved by QAOA in Qiskit *and* by classical solvers, side by side.
- **Impact:** redesigning the QAOA formulation raised the chance of finding the
  optimal portfolio from **5% to 41% (8×)**. The regime model, never shown
  recession dates, placed **all 36 NBER recession months** in its Inflationary or
  Stress regimes, and none in the calm ones.
- **Honest result:** classical brute force still wins outright at every size a
  laptop can simulate (1 ms vs 4 s at 12 assets). The project measures *why*,
  instead of assuming a quantum advantage.

## How it works

```mermaid
flowchart TD
    A["FRED macro data · 11 series since 1985"] --> B["Hidden Markov Model → 4 economic regimes"]
    P["ETF prices · Yahoo Finance"] --> C
    B --> C["Regime-aware expected return and risk"]
    C --> D["QUBO: choose K of N assets · one asset = one qubit"]
    D --> E["QAOA · Qiskit"]
    D --> F["Classical · brute force, simulated annealing"]
    E --> G{"Compare quality, speed, noise"}
    F --> G
    G --> H["Portfolio + benchmark report"]
    H -.-> I["Walk-forward evaluation"]
    classDef next stroke-dasharray: 5 5
    class I next
```

Choosing *which* assets to hold is a combinatorial problem. Written as a QUBO
(quadratic unconstrained binary optimization), it maps one asset to one qubit
and the best portfolio to the lowest-energy state of a quantum Hamiltonian —
which is what QAOA searches for.

## Key results

**1. The formulation matters 8× more than circuit depth.** Textbook QAOA enforces
"exactly K assets" with a penalty term; it learns to obey the rule but not to
rank portfolios, and scores *below random guessing*. Building the rule into the
circuit itself (an XY mixer starting from a Dicke state) plus a CVaR objective
lifts success from 5% to 41%. Adding circuit depth never comes close.

**2. The economy has detectable regimes, and they change the right answer.**

<img alt="Macro regimes detected since 1990 against the S&P 500 and NBER recessions" src="results/figures/regime_timeline.png">

| Regime | Optimal 3 of 8 ETFs | Why it makes sense |
|---|---|---|
| Expansion (calm) | SPY · QQQ · GLD | equities lead |
| Slowdown (late cycle) | SPY · QQQ · **TLT** | long Treasuries hedge a turn |
| Inflationary | QQQ · GLD · **DBC** | gold and commodities hedge inflation |
| Stress | SPY · QQQ · GLD | macro data confirms stress after markets bottom ([caveats](docs/RESEARCH.md#caveats)) |

QAOA matched the classical optimum in **5 of 5** regime problems.

**3. Real hardware noise erodes the quantum guarantees.** The constraint-preserving
circuit always returns a valid portfolio on a perfect simulator, but only 71% of
the time at a 1% gate-error rate, and 37% at 5%. Deeper circuits degrade faster.

**4. Classical wins today, and the project says so.** QAOA beats random guessing
by 3–8× and beats simulated annealing per sample, but exact enumeration is
thousands of times faster at every size that can be simulated.

Full tables, methodology and caveats: **[docs/RESEARCH.md](docs/RESEARCH.md)**.

### Replay the regime comparison

![QAOA picks and single-sample success rates by regime](results/figures/regime-comparison.svg)

[Open the five-row benchmark](results/benchmarks/portfolio_by_regime.csv). Compare `optimal_portfolio` with `qaoa_pick`, then inspect `qaoa_p_optimal`. For example, in Expansion the solver selects the same three assets as exhaustive search, yet only 6.1% of individual samples hit that optimum. The frequency measures solver behavior, not investment returns.

## Engineering highlights

- **No look-ahead bias, by construction.** Each macro series is shifted by its
  real publication delay (August CPI is not known until mid-September). Regimes
  use the HMM *forward filter* rather than the library's default smoothing,
  which quietly uses future data. Tests assert both directly.
- **Verified math.** 114+ tests, including checks that the QUBO, Ising model,
  Hamiltonian and gate-level circuit all produce *identical* energies, and that
  the default penalty provably guarantees a valid optimum.
- **Fair benchmarks.** Every quantum result is reported next to brute force,
  simulated annealing and random guessing, over multiple seeds.
- **Reproducible.** Every chart and table is regenerated by a script in
  `experiments/`; CI runs the test suite on Python 3.12 and 3.13.
- **Bugs caught in real data.** FRED silently truncates history without an
  explicit date range, and one credit series is licensed down to 3 years; both
  found and fixed (details in the research notes).

## Tech stack

**Quantum:** Qiskit, Qiskit Aer (statevector, shot-based, noisy simulation) ·
**ML & statistics:** hmmlearn (HMM), scikit-learn, SciPy ·
**Finance:** mean-variance optimization, regime-conditional moments, CVaR ·
**Data:** pandas, NumPy, FRED, Yahoo Finance · **Engineering:** pytest, GitHub Actions, matplotlib

## Quickstart

```bash
git clone https://github.com/Jkrek/quantum-macro-portfolio.git
cd quantum-macro-portfolio
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest

.venv/bin/python experiments/macro_regimes.py        # regimes + portfolio per regime
.venv/bin/python experiments/qaoa_depth.py           # formulation x depth sweep
.venv/bin/python experiments/noise_analysis.py       # hardware noise
.venv/bin/python experiments/scaling_analysis.py     # 5 -> 12 assets
.venv/bin/python experiments/readme_figures.py       # rebuild the chart above
```

No API keys needed. Data is downloaded once and cached in `data/`.

## Repository layout

```
src/qmp/
  data/           market prices, FRED macro series with publication lags
  features/       macro + market features, calendar-correct and causal
  models/         hidden Markov regime model, regime-conditional moments
  optimization/   Markowitz, QUBO, classical solvers, QAOA driver
  quantum/        Ising/Hamiltonian, QAOA circuits and mixers, noise models
  evaluation/     performance and solution-quality metrics
experiments/      one script per study; writes results/
docs/RESEARCH.md  methodology, full results, caveats
tests/            114+ offline tests
```

## Walk-forward evaluation

After installing the project, run `python -m qmp.evaluation.walk_forward` to generate a monthly ledger from the existing market and macro data loaders. This requires external data. Run `pytest tests/test_walk_forward.py` offline for synthetic checks.

After 60 months of returns, each decision fits a new four-state HMM using only release-adjusted observations through the prior month. The exact solver selects three of eight ETFs. The ledger compares it with equal weights, SPY and 60% SPY / 40% IEF. Every strategy pays ten basis points per dollar bought or sold including initial purchases. Turnover uses the prior weights after price drift. There is no terminal liquidation.

This tests the allocation objective with a classical solver. Historical input revisions and the fixed universe can still bias returns. No live trading or quantum advantage is implied.

## Roadmap

- [x] Classical portfolio foundation (returns, risk, Markowitz)
- [x] Portfolio selection as a QUBO, exact and annealing solvers
- [x] QAOA in Qiskit, verified against the exact optimum
- [x] Quantum benchmarking: mixers, CVaR, noise, depth, scaling
- [x] Macro data pipeline with publication lags
- [x] Macro regime detection (HMM), validated against NBER recessions
- [ ] ML expected-return forecasting
- [x] Walk-forward evaluator for the exact QUBO with costs vs. 60/40, equal weight and SPY
- [ ] Validate historical results with point-in-time vintages and compare monthly QAOA solutions
- [ ] Error mitigation and real-hardware runs

## Author

**Jared Krekeler** · [@Jkrek](https://github.com/Jkrek)

*Research project for learning and experimentation. Nothing here is investment advice.*
