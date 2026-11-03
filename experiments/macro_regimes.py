"""V0.6: detect macroeconomic regimes, then ask how the optimal portfolio changes.

    FRED macro (1990 ->) --release lags--> monthly features --HMM--> regimes
        -> validate against NBER recessions
        -> asset returns by regime (2006 ->, 8 ETFs)
        -> regime-conditional (mu, Sigma) -> QUBO -> classical optimum + QAOA

Honesty notes, also in the README:
  * Regime *labels* use filtered probabilities (data through each month only),
    lagged one month before they touch returns. The HMM *parameters* are fit
    on the full sample, so this is descriptive; V0.9's walk-forward backtest
    refits on expanding windows.
  * Some regimes have few months of ETF history (Stress is mostly 2008 and 2020),
    so their mean returns are noisy. Counts are reported next to every number.

Usage:
    python experiments/macro_regimes.py --k 3
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from _common import (
    BENCHMARKS, FIGURES, INK, INK_2, MUTED, NEUTRAL, legend, np, pd, plt, save_table,
    section, style_axes,
)
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullFormatter

from qmp.config import FULL_UNIVERSE
from qmp.data.macro_data import available_at, load_macro, load_nber_recessions
from qmp.data.market_data import load_prices
from qmp.evaluation.solvers import distribution_quality
from qmp.features.features import monthly_macro_features
from qmp.models.regime_model import (
    REGIME_FEATURES,
    REGIME_ORDER,
    RegimeModel,
    blend_moments,
    performance_by_regime,
    recession_overlap,
    regime_at_decision_time,
    regime_moments,
)
from qmp.optimization.classical_solver import brute_force, enumerate_landscape
from qmp.optimization.qaoa import run_qaoa
from qmp.optimization.qubo import build_portfolio_qubo

# Validated all-pairs (light): CVD worst 9.2, normal-vision worst 16.3.
REGIME_COLORS = {"Expansion": "#2a78d6", "Inflationary": "#eb6834",
                 "Slowdown": "#1baf7a", "Stress": "#4a3aa7"}
DIVERGING = LinearSegmentedColormap.from_list(
    "return", ["#a8322f", "#e34948", "#f3b1b0", "#f0efec", "#9ec5f4", "#3987e5", "#184f95"])

ETF_UNIVERSE = list(FULL_UNIVERSE)[:8]      # SPY QQQ IWM TLT IEF GLD VNQ DBC
ETF_START = "2006-03-01"                     # DBC's first full month: includes 2008


def runs(series: pd.Series):
    """Contiguous (start, end, value) runs of a categorical monthly series."""
    blocks = (series != series.shift()).cumsum()
    for _, block in series.groupby(blocks):
        yield block.index[0], block.index[-1], block.iloc[0]


def plot_timeline(spy: pd.Series, regimes: pd.Series, recession: pd.Series, path):
    fig = plt.figure(figsize=(12, 5.2))
    grid = fig.add_gridspec(3, 1, height_ratios=[5, 0.55, 0.35], hspace=0.08)
    ax_price, ax_regime, ax_nber = (fig.add_subplot(grid[i]) for i in range(3))

    ax_price.plot(spy.index, spy.values, color=INK, lw=1.4)
    ax_price.set_yscale("log")
    ax_price.set_yticks([25, 50, 100, 200, 400, 800])
    ax_price.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax_price.yaxis.set_minor_formatter(NullFormatter())
    ax_price.set_ylabel("SPY total-return price (log scale)", color=INK_2)
    ax_price.set_title("Detected macro regimes vs. the stock market and NBER recessions",
                       color=INK, loc="left", fontsize=11)
    style_axes(ax_price)
    ax_price.tick_params(labelbottom=False)

    month = pd.Timedelta(days=31)
    for start, end, regime in runs(regimes):
        ax_regime.axvspan(start - month, end, color=REGIME_COLORS[regime], lw=0)
    for start, end, flag in runs(recession):
        if flag == 1:
            ax_nber.axvspan(start - month, end, color=INK_2, lw=0)

    for ax, label in ((ax_regime, "Regime"), (ax_nber, "NBER")):
        ax.set_yticks([])
        ax.set_ylabel(label, color=INK_2, rotation=0, ha="right", va="center", fontsize=9)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(NEUTRAL)
    ax_regime.tick_params(labelbottom=False)
    ax_nber.tick_params(colors=INK_2, labelsize=9)
    for ax in (ax_price, ax_regime, ax_nber):
        ax.set_xlim(regimes.index[0] - month, regimes.index[-1])

    handles = [Patch(color=REGIME_COLORS[r], label=r) for r in REGIME_ORDER]
    handles.append(Patch(color=INK_2, label="NBER recession"))
    fig.legend(handles=handles, loc="upper right", ncol=5, frameon=False, fontsize=9,
               labelcolor=INK_2, bbox_to_anchor=(0.985, 0.975))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap(perf: pd.DataFrame, picks: dict, path):
    table = perf.pivot(index="regime", columns="asset", values="ann_return")
    table = table.loc[[r for r in REGIME_ORDER if r in table.index], ETF_UNIVERSE]
    months = perf.groupby("regime")["months"].first()

    limit = float(np.nanmax(np.abs(table.values)))
    fig, ax = plt.subplots(figsize=(10, 3.9))
    ax.imshow(table.values, cmap=DIVERGING, norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
    for i, regime in enumerate(table.index):
        for j, asset in enumerate(table.columns):
            value = table.iloc[i, j]
            strong = abs(value) > 0.55 * limit
            selected = asset in picks.get(regime, ())
            ax.text(j, i, f"{value:+.0%}", ha="center", va="center", fontsize=9,
                    color="white" if strong else INK, fontweight="bold" if selected else "normal")
            if selected:
                ax.add_patch(plt.Rectangle((j - 0.46, i - 0.42), 0.92, 0.84, fill=False,
                                           edgecolor=INK, lw=1.6))
    ax.set_xticks(range(len(table.columns)), table.columns, fontsize=9, color=INK)
    ax.set_yticks(range(len(table.index)),
                  [f"{r}  ({months[r]} mo)" for r in table.index], fontsize=9, color=INK)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Annualized return by regime — boxed: the QUBO-optimal 3-asset portfolio for that regime",
                 color=INK, loc="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--risk-aversion", type=float, default=2.0)
    parser.add_argument("--qaoa-depth", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    pd.set_option("display.width", 140)

    # ---- 1. Regimes from macro data, as it was known each month ---------------
    macro = load_macro(start="1985-01-01")
    monthly = monthly_macro_features(available_at(macro))[REGIME_FEATURES].loc["1990-06":].dropna()
    model = RegimeModel(n_regimes=4, seed=args.seed).fit(monthly)
    filtered = model.filtered_probabilities(monthly)
    regimes = model.most_likely(filtered)

    section(f"HMM regimes: {len(monthly)} months, {monthly.index[0]:%Y-%m} → {monthly.index[-1]:%Y-%m}")
    print("Mean feature values per regime (original units):")
    print(model.regime_profiles().round(2).to_string())
    print("\nExpected duration once entered (months):")
    print(model.expected_duration_months().round(1).to_string())
    print("\nShare of months in each regime:")
    print(regimes.value_counts(normalize=True).reindex(model.regime_names).round(3).to_string())

    recession = load_nber_recessions(start="1990-01-01")
    overlap = recession_overlap(regimes, recession)
    section("Validation against NBER recessions (never used as a feature)")
    print(overlap.reindex(model.regime_names).round(3).to_string())
    total = int(recession.loc[regimes.index[0]:regimes.index[-1]].sum())
    print(f"\n{total} NBER recession months in sample; "
          f"base rate {recession.loc[regimes.index[0]:].mean():.1%}")

    pd.DataFrame({"regime": regimes, **filtered}).to_csv(BENCHMARKS / "regimes_filtered.csv")
    model.regime_profiles().to_csv(BENCHMARKS / "regime_profiles.csv")
    overlap.to_csv(BENCHMARKS / "regime_nber_overlap.csv")

    # ---- 2. How assets behave in each regime ----------------------------------
    prices = load_prices(ETF_UNIVERSE, start=ETF_START)
    monthly_returns = prices.resample("ME").last().pct_change().dropna()
    decision_regimes = regime_at_decision_time(regimes)
    perf = performance_by_regime(monthly_returns, decision_regimes)
    section(f"Asset returns by regime ({ETF_START[:7]} →, regime known at start of month)")
    print(perf.pivot(index="asset", columns="regime", values="ann_return")
          .reindex(ETF_UNIVERSE)[[r for r in REGIME_ORDER if r in perf.regime.unique()]]
          .to_string(float_format="{:+.1%}".format))
    save_table(perf, "asset_performance_by_regime.csv")

    # ---- 3. The optimal portfolio per regime: classical vs QAOA ---------------
    moments = regime_moments(monthly_returns, decision_regimes)
    rows, picks = [], {}
    unconditional = (monthly_returns.mean() * 12, monthly_returns.cov() * 12)
    for name, (mu, sigma) in [("All history", unconditional), *moments.items()]:
        qubo = build_portfolio_qubo(mu, sigma, k=args.k, risk_aversion=args.risk_aversion)
        landscape = enumerate_landscape(qubo)
        exact = brute_force(qubo)
        qaoa = run_qaoa(qubo, p=args.qaoa_depth, mixer="xy_complete", objective="cvar",
                        init="interp", n_restarts=3, maxiter=400, seed=args.seed)
        quality = distribution_quality(qaoa.probabilities, landscape, feasible_only=True)
        chosen = qubo.selected(exact.x)
        if name != "All history":
            picks[name] = chosen
        weights = np.asarray(exact.x) / args.k
        rows.append({
            "regime": name,
            "months": len(monthly_returns) if name == "All history"
                      else int((decision_regimes.reindex(monthly_returns.index) == name).sum()),
            "optimal_portfolio": "+".join(chosen),
            "exp_return": float(weights @ mu.to_numpy()),
            "volatility": float(np.sqrt(weights @ sigma.to_numpy() @ weights)),
            "qaoa_pick": "+".join(qubo.selected(qaoa.x)),
            "qaoa_agrees": bool(np.array_equal(qaoa.x, exact.x)),
            "qaoa_p_optimal": quality["p_optimal"],
            "random_p_optimal": 1 / landscape.feasible.sum(),
        })
    table = pd.DataFrame(rows)
    section(f"Optimal {args.k}-of-{len(ETF_UNIVERSE)} portfolio per regime "
            f"(lambda={args.risk_aversion:g}; QAOA = XY complete + CVaR, p={args.qaoa_depth})")
    print(table.to_string(index=False, float_format="{:.3f}".format))
    save_table(table, "portfolio_by_regime.csv")

    # ---- 4. Today's reading: regime-weighted moments ---------------------------
    latest = filtered.iloc[-1]
    mu_now, sigma_now = blend_moments(latest, moments)
    qubo_now = build_portfolio_qubo(mu_now, sigma_now, k=args.k, risk_aversion=args.risk_aversion)
    section(f"Latest filtered regime probabilities ({filtered.index[-1]:%Y-%m})")
    print(latest.round(3).to_string())
    print(f"Regime-weighted optimal portfolio: {'+'.join(qubo_now.selected(brute_force(qubo_now).x))}"
          "  (model output for research, not investment advice)")

    plot_timeline(load_prices(["SPY"], start="1993-02-01")["SPY"].resample("ME").last(),
                  regimes, recession, FIGURES / "regime_timeline.png")
    plot_heatmap(perf, picks, FIGURES / "regime_heatmap.png")
    print("\nSaved figures results/figures/regime_timeline.png, regime_heatmap.png")


if __name__ == "__main__":
    main()
