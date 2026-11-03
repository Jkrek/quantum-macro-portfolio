"""Build the README hero chart from saved benchmark results (no recomputation).

Run after experiments/qaoa_depth.py. Writes light and dark variants so the
chart reads correctly in either GitHub theme (the README picks one with
<picture> and prefers-color-scheme).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from _common import BENCHMARKS, FIGURES, pd, plt

THEMES = {
    "light": dict(ink="#0b0b0b", ink_2="#52514e", highlight="#2a78d6", bar="#c9c8c2",
                  grid="#e2e1dc", ref="#52514e"),
    "dark": dict(ink="#ffffff", ink_2="#c3c2b7", highlight="#3987e5", bar="#5f5e5a",
                 grid="#383835", ref="#c3c2b7"),
}

LABELS = {
    "penalty + expectation": "Textbook QAOA\n(penalty + mean energy)",
    "penalty + CVaR": "Penalty + CVaR objective",
    "XY ring + CVaR": "Constraint-preserving mixer\n(XY ring) + CVaR",
    "XY complete + CVaR": "Constraint-preserving mixer\n(XY complete) + CVaR",
}


def hero(theme: str, depth: int = 1):
    c = THEMES[theme]
    summary = pd.read_csv(BENCHMARKS / "qaoa_depth_summary.csv")
    row = summary[summary["p"] == depth].set_index("config")
    order = list(LABELS)
    values = row.loc[order, "p_optimal"]
    errors = row.loc[order, "p_optimal_std"]
    best = values.idxmax()
    gain = values[best] / values["penalty + expectation"]
    random_guess = 0.10  # 1 of C(5, 2) = 10 valid portfolios

    fig, ax = plt.subplots(figsize=(10, 4.6))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    y = range(len(order))[::-1]
    colors = [c["highlight"] if name == best else c["bar"] for name in order]
    ax.barh(list(y), values, height=0.62, color=colors, xerr=errors,
            error_kw=dict(ecolor=c["ink_2"], lw=1, capsize=3))
    for yi, name in zip(y, order):
        x = values[name] + errors[name] + 0.01
        if abs(x + 0.012 - random_guess) < 0.02:   # keep labels clear of the reference line
            x = random_guess + 0.01
        ax.text(x, yi, f"{values[name]:.0%}", va="center",
                fontsize=11, color=c["ink"], fontweight="bold" if name == best else "normal")
    ax.axvline(random_guess, color=c["ref"], lw=1.2, ls="--")
    ax.text(random_guess + 0.004, len(order) - 0.45, "random guess (10%)", color=c["ink_2"],
            fontsize=9, va="bottom")

    ax.set_yticks(list(y), [LABELS[name] for name in order], fontsize=10, color=c["ink"])
    ax.set_xlim(0, max(values + errors) * 1.18)
    ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.tick_params(axis="x", colors=c["ink_2"], labelsize=9)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=c["grid"], lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(c["grid"])
    ax.set_xlabel("Probability a single QAOA measurement is the optimal portfolio  "
                  "(mean ± std over 5 seeds, depth p = 1)", color=c["ink_2"], fontsize=9)
    fig.suptitle(f"Constraint-aware QAOA finds the optimal portfolio {gain:.0f}× more often",
                 x=0.01, y=0.975, ha="left", color=c["ink"], fontsize=14, fontweight="bold")
    fig.text(0.01, 0.885, "Choose 2 of 5 ETFs (SPY, QQQ, TLT, GLD, IWM) to maximize return "
             "for risk · simulated in Qiskit · verified against brute force",
             ha="left", color=c["ink_2"], fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    path = FIGURES / f"hero_{theme}.png"
    fig.savefig(path, dpi=180, transparent=True)
    plt.close(fig)
    return path, gain


if __name__ == "__main__":
    for theme in THEMES:
        path, gain = hero(theme)
        print(f"Saved {path.relative_to(FIGURES.parents[1])}  (gain {gain:.1f}x)")
