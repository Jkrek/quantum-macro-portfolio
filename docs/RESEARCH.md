# Research notes

The detailed version of everything summarized in the [README](../README.md):
the formulation, every experiment's numbers, and the caveats behind them. All
results are reproducible with the scripts in `experiments/`; raw and summary
tables are in `results/benchmarks/`.

## 1. The optimization problem

Choose exactly K assets, held in equal weight, to minimize

    f(x) = λ (x/K)ᵀ Σ (x/K) − μᵀ (x/K) + P (Σᵢ xᵢ − K)²,     xᵢ ∈ {0, 1}

- μ, Σ: annualized expected returns and covariance
- λ: risk aversion (default 2)
- P: penalty enforcing the cardinality constraint

Energies read directly as *risk penalty − expected return* of the portfolio
actually held. The default P is 1.1× a provable bound (`minimum_safe_penalty`):
flipping one bit changes the objective by at most Bᵢ = |Qᵢᵢ| + 2Σⱼ|Qᵢⱼ|, so any
P > maxᵢ Bᵢ makes every infeasible assignment strictly worse than some feasible
one. A test checks this on 60 random instances.

**To a quantum circuit:** substituting xᵢ = (1 − zᵢ)/2 gives an Ising model,
and replacing zᵢ with Pauli-Z gives a diagonal Hamiltonian whose ground state is
the optimal portfolio. Tests verify the QUBO, Ising, Hamiltonian and gate-level
circuit all produce identical energies — the last one against explicit matrix
exponentials.

## 2. QAOA design choices

| Knob | Options | Why it matters |
|---|---|---|
| Mixer | `x` · `xy_ring` · `xy_complete` | `x` explores all 2ⁿ assignments and needs the penalty. The XY mixers start from a Dicke state (equal superposition of all exactly-K portfolios) and conserve Hamming weight, so every measurement is valid and the penalty disappears. |
| Objective | `expectation` · `cvar` | Only the best measurement is traded, so CVaR (mean of the best α = 25% of samples) targets what matters. |
| Init | `random` · `interp` | INTERP solves depth p−1 and stretches the angles into depth p; deeper circuits never start worse than shallower ones. |
| Execution | statevector · Aer shots · Aer + noise | Ideal amplitudes, finite sampling, or depolarizing / thermal-relaxation noise. |

Dicke state preparation uses exact state initialization, a simulator
convenience; gate counts exclude it. Real hardware would use the linear-depth
Bärtschi–Eidenbenz construction.

## 3. Findings: QAOA

Universe SPY, QQQ, TLT, GLD, IWM (2010-01 → 2026-08), K=2, λ=2. Exact optimum
**QQQ+GLD** (SPY+QQQ for λ ≤ 1, SPY+TLT for λ ≥ 10).

### Formulation matters far more than depth

P(single measurement is the optimal portfolio), mean of 5 seeds
(`experiments/qaoa_depth.py`):

| Formulation | p=1 | p=3 | p=6 | 2-qubit gates at p=1 |
|---|---|---|---|---|
| Penalty + expectation (textbook) | 0.051 | 0.081 | 0.104 | 20 |
| Penalty + CVaR | 0.072 | 0.145 | 0.229 | 20 |
| XY ring + CVaR | 0.295 | 0.290 | 0.331 | 40 |
| XY complete + CVaR | **0.409** | 0.335 | 0.316 | 60 |

Random guessing among the 10 valid portfolios scores 0.100. The textbook
version is *worse than random* until p=5: minimizing mean energy against a large
penalty mostly teaches the circuit to output exactly K assets rather than to rank
the valid portfolios — the penalty (≈0.17) dwarfs the gaps between them
(≈0.004–0.07). Simulated annealing hits the same wall: every feasible portfolio
is a local minimum under single-bit flips.

![QAOA depth sweep](../results/figures/qaoa_depth.png)

### Depth barely helps, and hurts under noise

With the XY mixer, ideal-simulator quality is flat in p while gate count grows
linearly. Under noise the extra depth is pure cost (`experiments/noise_analysis.py`,
angles trained noiselessly then executed with noise):

| Two-qubit error | P(optimal), p=1 | P(optimal), p=4 | P(valid), p=1 | P(valid), p=4 |
|---|---|---|---|---|
| 0 | 0.340 | 0.259 | 1.000 | 1.000 |
| 0.1% | 0.322 | 0.225 | 0.963 | 0.898 |
| 0.5% | 0.261 | 0.133 | 0.837 | 0.617 |
| 1% | 0.203 | 0.079 | 0.714 | 0.455 |
| 5% | 0.050 | 0.033 | 0.368 | 0.315 |

### "Hard" constraints are only hard on an ideal device

The XY mixer *guarantees* a valid K-asset portfolio — with noiseless gates. A
depolarizing error moves the state out of the fixed-cardinality subspace, so
P(valid) decays with error rate (table above). Thermal relaxation shows the same
through coherence time: at T1 = 20 µs, p=4 keeps only 35% of shots valid.

![Noise analysis](../results/figures/noise_analysis.png)

### Classical optimization wins at every simulable size

`experiments/scaling_analysis.py`, K=3, QAOA = XY ring + CVaR, p=2:

| Assets | Valid portfolios | Brute force | QAOA runtime | QAOA P(optimal) | SA P(optimal) | Random |
|---|---|---|---|---|---|---|
| 5 | 10 | <0.1 ms | 0.3 s | 0.291 | 0.193 | 0.100 |
| 8 | 56 | <0.1 ms | 1.3 s | 0.155 | 0.057 | 0.018 |
| 12 | 220 | 1 ms | 4.4 s | 0.036 | 0.016 | 0.005 |

QAOA stays 3–8× above random and beats simulated annealing per sample, but brute
force is exact and thousands of times faster. On anything small enough to
simulate, the research value is in *which formulation choices matter*, not in a
speedup.

![Scaling analysis](../results/figures/scaling_analysis.png)

## 4. Findings: macro regimes

`experiments/macro_regimes.py`. A 4-state Gaussian HMM (full covariance, best of
20 EM initializations) over six monthly features: yield curve, inflation YoY,
12-month unemployment change, industrial production YoY, Baa–Treasury credit
spread, VIX. 436 months, 1990-06 → 2026-09.

### What the regimes look like

| Regime | Yield curve | Inflation | Δ Unemployment | Ind. production | Credit spread | VIX | Share | Avg. duration |
|---|---|---|---|---|---|---|---|---|
| Expansion | 0.72 | 2.6% | −0.37 | +2.2% | 1.85 | 14.5 | 40% | 36 mo |
| Slowdown | 0.44 | 1.8% | −0.44 | +3.1% | 2.29 | 21.6 | 18% | 20 mo |
| Inflationary | 1.55 | 3.6% | +0.01 | +1.9% | 2.56 | 21.2 | 31% | 22 mo |
| Stress | 1.50 | 1.9% | +1.81 | −5.1% | 3.16 | 29.1 | 11% | 16 mo |

Names are assigned from the fitted means in standardized units: Stress first
(widest spreads, highest VIX, rising unemployment, falling output), then the
calmest remaining state is Expansion, then the higher-inflation state is
Inflationary.

### Validation against NBER recessions

NBER dates are never used as an input. Of the 36 recession months in sample,
**all 36** fall in Inflationary (20) or Stress (16); **none** in Expansion or
Slowdown. P(recession | Stress) is 33% against an 8.3% base rate. Recessions
tend to *begin* in the Inflationary regime (1990 and 2008 both followed oil-price
spikes) and are confirmed as Stress only once unemployment has risen.

### The optimal portfolio changes with the regime

Regime-conditional μ and Σ from 8 ETFs (2006-03 →, regime label known at the
start of each month); 3 of 8 assets, λ=2:

| Regime | Months | Optimal portfolio | QAOA agrees | QAOA P(optimal) |
|---|---|---|---|---|
| All history | 245 | SPY + QQQ + GLD | ✓ | 0.251 |
| Expansion | 102 | SPY + QQQ + GLD | ✓ | 0.061 |
| Slowdown | 33 | SPY + QQQ + **TLT** | ✓ | 0.241 |
| Inflationary | 70 | QQQ + GLD + **DBC** | ✓ | 0.077 |
| Stress | 40 | SPY + QQQ + GLD | ✓ | 0.190 |

Random guessing is 0.018 (1 of 56). The picks follow textbook macro intuition:
commodities and gold in inflation, long Treasuries as the late-cycle hedge.

![Returns by regime](../results/figures/regime_heatmap.png)

### Caveats

- **Macro data lags markets.** Stress shows the *highest* equity returns because
  the macro data confirms stress after the market has already bottomed (2009,
  2020): by the time the label is known, the recovery is under way. A strategy
  that de-risks on a Stress signal would sell near the low.
- **Descriptive, not yet walk-forward.** Labels use filtered probabilities (data
  through each month only) lagged one month, but HMM *parameters* are fit on the
  full sample. V0.9 refits on expanding windows.
- **Small samples.** Slowdown has 33 months of ETF history; its mean returns are
  noisy. Counts are reported next to every estimate.
- **Overconfident probabilities.** Full-covariance HMMs often put ~100% on one
  regime. A diagonal covariance gives softer probabilities at some cost in fit.

## 5. Avoiding look-ahead bias

Macro data is the easiest way to build a backtest that could never have been
traded. August CPI is stamped `2026-08-01` on FRED but published in
mid-September. So:

- every series carries a `release_lag_days`, and `available_at` re-indexes each
  observation by when it could first have been read;
- every change (YoY, 3-month) uses calendar offsets, not row counts, so it is
  correct on the irregular index of release dates;
- regimes use the HMM **forward filter** (data through t), never hmmlearn's
  default forward-backward smoothing, which lets later data relabel the past;
- regime labels are shifted one month before they touch returns;
- rolling z-scores use trailing windows only.

Each property has a test that asserts it directly — for example, appending
future months must leave every earlier filtered probability unchanged.

Remaining gap: FRED serves *revised* values. GDP and payrolls are revised
substantially after first release; a fully honest backtest needs the real-time
vintages in ALFRED, the one piece here that requires an API key.

## 6. Data notes

- FRED's graph endpoint returns only a series' default chart window (as little
  as 3 years) unless `cosd`/`coed` are passed explicitly — silently truncating
  history. The loader always passes them.
- FRED serves the ICE BofA high-yield OAS with ~3 years of history for licensing
  reasons; the Moody's Baa–10y spread (`BAA10Y`, 1986 →) is used instead.
- Dividends and splits are included (adjusted prices).

## 7. Next steps

- **V0.7** ML expected returns (gradient boosting on macro + market features),
  compared against historical-mean and regime-mean μ
- **V0.9** walk-forward backtest with turnover and transaction costs; benchmarks:
  60/40, equal weight, SPY, unconditional Markowitz
- Warm-started QAOA from the continuous Markowitz relaxation
- Error mitigation, to test whether P(valid) can be recovered under noise
- Real-time ALFRED vintages
