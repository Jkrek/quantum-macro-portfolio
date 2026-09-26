"""Shared setup for the V0.4 benchmarking experiments: data, problem, plot style."""

import sys
from pathlib import Path

# Run from a clone without installing the package first.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qmp.config import RESULTS_DIR, SCALING_ORDER
from qmp.data.market_data import compute_returns, load_prices
from qmp.optimization import markowitz
from qmp.optimization.qubo import build_portfolio_qubo

# Categorical palette (validated slots 1-4) plus neutrals.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#4a3aa7"]
NEUTRAL = "#b8b7b1"
MUTED = "#e2e1dc"
INK = "#0b0b0b"
INK_2 = "#52514e"

FIGURES = RESULTS_DIR / "figures"
BENCHMARKS = RESULTS_DIR / "benchmarks"


def section(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}", flush=True)


def style_axes(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(NEUTRAL)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis=grid_axis, color=MUTED, linewidth=0.8)
    ax.set_axisbelow(True)


def label_plot(ax, title, xlabel, ylabel):
    ax.set_title(title, color=INK, loc="left", fontsize=10)
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    style_axes(ax)


def legend(ax_or_fig, **kwargs):
    kwargs.setdefault("frameon", False)
    kwargs.setdefault("fontsize", 9)
    kwargs.setdefault("labelcolor", INK_2)
    ax_or_fig.legend(**kwargs)


def load_problem(n_assets: int, k: int, risk_aversion: float = 2.0):
    """Build the portfolio QUBO for the first `n_assets` of the scaling universe."""
    tickers = SCALING_ORDER[:n_assets]
    returns = compute_returns(load_prices(tickers))
    mu = markowitz.expected_returns(returns)
    sigma = markowitz.covariance_matrix(returns)
    return build_portfolio_qubo(mu, sigma, k=k, risk_aversion=risk_aversion), mu, sigma


def save_table(frame: pd.DataFrame, name: str, index: bool = False):
    path = BENCHMARKS / name
    frame.to_csv(path, index=index)
    print(f"\nSaved {path.relative_to(RESULTS_DIR.parent)}")


def mean_std(frame: pd.DataFrame, group_cols, value_cols) -> pd.DataFrame:
    """Average repeated seeds, keeping the spread."""
    grouped = frame.groupby(group_cols)[value_cols]
    out = grouped.mean()
    for col in value_cols:
        out[f"{col}_std"] = grouped.std()[col]
    return out.reset_index()


def errorband(ax, x, mean, std, color, label):
    ax.plot(x, mean, color=color, lw=2, marker="o", ms=5, label=label)
    if std is not None:
        ax.fill_between(x, np.asarray(mean) - np.asarray(std), np.asarray(mean) + np.asarray(std),
                        color=color, alpha=0.15, linewidth=0)


__all__ = ["plt", "np", "pd", "SERIES", "NEUTRAL", "MUTED", "INK", "INK_2", "FIGURES",
           "BENCHMARKS", "section", "style_axes", "label_plot", "legend", "load_problem",
           "save_table", "mean_std", "errorband"]
