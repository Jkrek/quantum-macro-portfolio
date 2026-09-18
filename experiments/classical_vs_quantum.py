"""First concrete milestone: pick K of 5 ETFs, classically and with QAOA.

    5 ETFs -> prices -> returns -> mu, Sigma -> Markowitz (continuous)
           -> QUBO -> brute force / simulated annealing / QAOA (p = 1..3) -> compare

Usage:
    python experiments/classical_vs_quantum.py --risk-aversion 2 --k 2 --depths 1 2 3
"""

import argparse
import itertools

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from qmp.config import FIRST_UNIVERSE, RESULTS_DIR
from qmp.data.market_data import compute_returns, load_prices
from qmp.evaluation.metrics import summary_table
from qmp.evaluation.solvers import approximation_ratio, distribution_quality
from qmp.optimization import markowitz
from qmp.optimization.classical_solver import brute_force, enumerate_landscape, simulated_annealing
from qmp.optimization.qaoa import run_qaoa
from qmp.optimization.qubo import build_portfolio_qubo

HIGHLIGHT = "#2a78d6"   # palette slot 1
NEUTRAL = "#b8b7b1"
MUTED = "#e2e1dc"
INK = "#0b0b0b"
INK_2 = "#52514e"


def section(title):
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(NEUTRAL)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="y", color=MUTED, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_frontier(mu, sigma, frontier, weights, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(frontier["volatility"], frontier["return"], color=HIGHLIGHT, lw=2,
            label="Efficient frontier (long-only)")
    vols = np.sqrt(np.diag(sigma))
    ax.scatter(vols, mu, s=60, color=NEUTRAL, edgecolor="white", linewidth=2, zorder=3)
    for t, v, m in zip(mu.index, vols, mu):
        ax.annotate(t, (v, m), xytext=(6, 4), textcoords="offset points", color=INK, fontsize=9)
    for name, w, marker, size in [("Min variance", weights["min_variance"], "D", 80),
                                  ("Max Sharpe", weights["max_sharpe"], "*", 320)]:
        ax.scatter(markowitz.portfolio_volatility(w, sigma), markowitz.portfolio_return(w, mu),
                   marker=marker, s=size, color=INK, edgecolor="white", linewidth=2, zorder=4, label=name)
    ax.set_xlabel("Annualized volatility", color=INK_2)
    ax.set_ylabel("Annualized expected return", color=INK_2)
    ax.set_title("Assets and the Markowitz efficient frontier", color=INK, loc="left", fontsize=11)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    style_axes(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_qaoa_distributions(qubo, landscape, qaoa_results, path):
    """Probability QAOA assigns to each feasible portfolio (best -> worst), plus all infeasible."""
    feasible_idx = np.flatnonzero(landscape.feasible)
    feasible_idx = feasible_idx[np.argsort(landscape.energies[feasible_idx])]
    names = ["+".join(qubo.selected(landscape.bitstrings[i])) for i in feasible_idx] + ["infeasible"]
    colors = [HIGHLIGHT if landscape.optimal_mask()[i] else NEUTRAL for i in feasible_idx] + [MUTED]
    uniform = 2.0 ** -qubo.n

    fig, axes = plt.subplots(1, len(qaoa_results), figsize=(4.2 * len(qaoa_results), 4.2),
                             sharey=True, squeeze=False)
    for ax, res in zip(axes[0], qaoa_results):
        probs = np.append(res.probabilities[feasible_idx], res.probabilities[~landscape.feasible].sum())
        ax.bar(range(len(probs)), probs, color=colors, width=0.8, edgecolor="white", linewidth=2)
        ax.axhline(uniform, color=INK_2, lw=1, ls="--")
        ax.set_xticks(range(len(probs)), names, rotation=70, ha="right", fontsize=8)
        ax.set_title(f"p = {res.p}", color=INK, loc="left", fontsize=10)
        style_axes(ax)
    axes[0, 0].set_ylabel("Probability of measuring", color=INK_2)
    n_infeasible = int((~landscape.feasible).sum())
    handles = [Patch(color=HIGHLIGHT, label="Optimal portfolio"),
               Patch(color=NEUTRAL, label="Other feasible portfolios (best → worst)"),
               Patch(color=MUTED, label=f"All {n_infeasible} infeasible bitstrings, summed"),
               Line2D([], [], color=INK_2, lw=1, ls="--", label="Uniform guess, per bitstring")]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=8, labelcolor=INK_2)
    fig.suptitle("QAOA output distribution by circuit depth", color=INK, x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tickers", nargs="+", default=FIRST_UNIVERSE)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--risk-aversion", type=float, default=2.0)
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    figures, benchmarks, portfolios = (RESULTS_DIR / d for d in ("figures", "benchmarks", "portfolios"))
    pd.set_option("display.float_format", "{:.4f}".format)
    pd.set_option("display.width", 120)

    # ---- V0.1: market data and classical portfolio theory -------------------
    prices = load_prices(args.tickers)
    returns = compute_returns(prices)
    section(f"Market data: {len(returns)} daily returns, "
            f"{returns.index[0].date()} → {returns.index[-1].date()}")
    print(summary_table(returns))
    print("\nCorrelation matrix:")
    print(returns.corr())

    mu = markowitz.expected_returns(returns)
    sigma = markowitz.covariance_matrix(returns)
    weights = {
        "min_variance": markowitz.min_variance(sigma),
        "max_sharpe": markowitz.max_sharpe(mu, sigma),
        f"mean_variance_lambda{args.risk_aversion:g}": markowitz.mean_variance(mu, sigma, args.risk_aversion),
        "equal_weight": pd.Series(1 / len(mu), index=mu.index),
    }
    weights_df = pd.DataFrame(weights).T
    weights_df["exp_return"] = [markowitz.portfolio_return(w, mu) for w in weights.values()]
    weights_df["volatility"] = [markowitz.portfolio_volatility(w, sigma) for w in weights.values()]
    weights_df["sharpe"] = weights_df["exp_return"] / weights_df["volatility"]
    section("Continuous Markowitz portfolios (historical-mean mu)")
    print(weights_df)
    weights_df.to_csv(portfolios / "markowitz_weights.csv")
    plot_frontier(mu, sigma, markowitz.efficient_frontier(mu, sigma), weights, figures / "efficient_frontier.png")

    # ---- V0.2: binary selection as a QUBO -----------------------------------
    qubo = build_portfolio_qubo(mu, sigma, k=args.k, risk_aversion=args.risk_aversion)
    landscape = enumerate_landscape(qubo)
    section(f"QUBO: choose K={args.k} of {qubo.n} (lambda={args.risk_aversion:g}, penalty P={qubo.penalty:.4f})")
    print("Q matrix:")
    print(pd.DataFrame(qubo.Q, index=qubo.labels, columns=qubo.labels))

    feasible = []
    for combo in itertools.combinations(range(qubo.n), args.k):
        x = np.isin(range(qubo.n), combo).astype(int)
        w = x / args.k
        feasible.append({"portfolio": "+".join(qubo.selected(x)), "energy": qubo.evaluate(x),
                         "exp_return": markowitz.portfolio_return(w, mu),
                         "volatility": markowitz.portfolio_volatility(w, sigma)})
    feasible = pd.DataFrame(feasible).sort_values("energy").reset_index(drop=True)
    feasible["sharpe"] = feasible["exp_return"] / feasible["volatility"]
    print(f"\nAll {len(feasible)} feasible equal-weight portfolios, best first:")
    print(feasible)
    feasible.to_csv(portfolios / "feasible_portfolios.csv", index=False)

    sweep = []
    for lam in [0, 0.5, 1, 2, 5, 10, 25, 100]:
        bf = brute_force(build_portfolio_qubo(mu, sigma, k=args.k, risk_aversion=lam))
        sweep.append({"lambda": lam, "optimal_portfolio": "+".join(qubo.selected(bf.x))})
    print("\nHow the optimal pick moves with risk aversion:")
    print(pd.DataFrame(sweep).to_string(index=False))

    # ---- V0.3: classical solvers vs QAOA ------------------------------------
    rows = []
    exact = brute_force(qubo)
    rows.append({"solver": "brute_force", "portfolio": "+".join(qubo.selected(exact.x)),
                 "energy": exact.energy, "approx_ratio": 1.0, "p_optimal": 1.0,
                 "p_feasible": 1.0, "runtime_s": exact.runtime_s})

    sa = simulated_annealing(qubo, seed=args.seed)
    reads = sa.info["read_energies"]
    rows.append({"solver": "simulated_annealing", "portfolio": "+".join(qubo.selected(sa.x)),
                 "energy": sa.energy, "approx_ratio": approximation_ratio(sa.energy, landscape),
                 "p_optimal": float(np.isclose(reads, landscape.e_min, rtol=0, atol=1e-9).mean()),
                 "p_feasible": float(qubo.is_feasible(sa.info["reads"]).mean()),
                 "runtime_s": sa.runtime_s})

    qaoa_results = []
    for p in args.depths:
        res = run_qaoa(qubo, p=p, seed=args.seed)
        qaoa_results.append(res)
        q = distribution_quality(res.probabilities, landscape)
        rows.append({"solver": f"qaoa_p{p}", "portfolio": "+".join(qubo.selected(res.x)),
                     "energy": res.energy, "approx_ratio": approximation_ratio(res.energy, landscape),
                     "p_optimal": q["p_optimal"], "p_feasible": q["p_feasible"],
                     "expected_approx_ratio": q["expected_approx_ratio"],
                     "most_likely": "+".join(qubo.selected(res.most_likely_x)) or "(none)",
                     "runtime_s": res.runtime_s, "func_evals": res.n_function_evals,
                     **res.circuit_stats})

    uniform = distribution_quality(np.full(2**qubo.n, 2.0**-qubo.n), landscape)
    rows.append({"solver": "uniform_random_guess", "p_optimal": uniform["p_optimal"],
                 "p_feasible": uniform["p_feasible"],
                 "expected_approx_ratio": uniform["expected_approx_ratio"]})

    comparison = pd.DataFrame(rows).set_index("solver")
    section("Solver comparison")
    print(comparison.to_string(na_rep="-"))
    print("\np_optimal / p_feasible: probability a single sample (SA read or QAOA shot) is optimal / feasible.\n"
          "approx_ratio: best sampled solution; expected_approx_ratio: average sample. 1 = optimal.")
    comparison.to_csv(benchmarks / "classical_vs_quantum.csv")
    plot_qaoa_distributions(qubo, landscape, qaoa_results, figures / "qaoa_distributions.png")
    print(f"\nSaved tables to {benchmarks.relative_to(RESULTS_DIR.parent)}/, "
          f"{portfolios.relative_to(RESULTS_DIR.parent)}/ and figures to {figures.relative_to(RESULTS_DIR.parent)}/")


if __name__ == "__main__":
    main()
