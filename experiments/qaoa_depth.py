"""V0.4: does deeper QAOA give better portfolios, and does the formulation matter?

Crosses circuit depth p against four algorithm variants:

    penalty + expectation   the textbook version (V0.3 baseline)
    penalty + CVaR          optimize the best tail of samples, not the mean
    XY ring + CVaR          hard constraint: exactly K assets by construction
    XY complete + CVaR      same, with denser (deeper) mixing

Every configuration is repeated over several seeds, because a single COBYLA run
lands in a different local optimum each time and one run proves nothing.

Usage:
    python experiments/qaoa_depth.py --max-depth 6 --seeds 5
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from _common import (
    FIGURES, INK_2, SERIES, errorband, label_plot, legend, load_problem, mean_std,
    np, pd, plt, save_table, section,
)

from qmp.evaluation.solvers import approximation_ratio, distribution_quality
from qmp.optimization.classical_solver import enumerate_landscape
from qmp.optimization.qaoa import run_qaoa

CONFIGS = [
    ("penalty + expectation", dict(mixer="x", objective="expectation")),
    ("penalty + CVaR", dict(mixer="x", objective="cvar")),
    ("XY ring + CVaR", dict(mixer="xy_ring", objective="cvar")),
    ("XY complete + CVaR", dict(mixer="xy_complete", objective="cvar")),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-assets", type=int, default=5)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--risk-aversion", type=float, default=2.0)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--cvar-alpha", type=float, default=0.25)
    parser.add_argument("--maxiter", type=int, default=400)
    args = parser.parse_args()

    qubo, mu, _ = load_problem(args.n_assets, args.k, args.risk_aversion)
    landscape = enumerate_landscape(qubo)
    optimum = "+".join(qubo.selected(landscape.bitstrings[np.argmin(landscape.energies)]))
    section(f"Depth sweep: {args.n_assets} assets ({', '.join(qubo.labels)}), K={args.k}, "
            f"lambda={args.risk_aversion:g}\nExact optimum: {optimum} at energy {landscape.e_min:.4f}")

    rows = []
    for name, config in CONFIGS:
        for p in range(1, args.max_depth + 1):
            for seed in range(args.seeds):
                result = run_qaoa(qubo, p=p, cvar_alpha=args.cvar_alpha, init="interp",
                                  n_restarts=3, maxiter=args.maxiter, seed=seed, **config)
                quality = distribution_quality(result.probabilities, landscape, feasible_only=True)
                rows.append({
                    "config": name, "p": p, "seed": seed,
                    "p_optimal": quality["p_optimal"],
                    "p_feasible": quality["p_feasible"],
                    "approx_ratio_given_feasible": quality["expected_approx_ratio"],
                    "best_sample_ratio": approximation_ratio(result.energy, landscape, True),
                    "found_optimum": float(np.isclose(result.energy, landscape.e_min)),
                    "depth": result.circuit_stats["depth"],
                    "two_qubit_gates": result.circuit_stats["two_qubit_gates"],
                    "runtime_s": result.runtime_s,
                })
            print(f"  {name:<24} p={p}  "
                  f"P(opt)={np.mean([r['p_optimal'] for r in rows[-args.seeds:]]):.3f}", flush=True)

    raw = pd.DataFrame(rows)
    value_cols = ["p_optimal", "p_feasible", "approx_ratio_given_feasible",
                  "best_sample_ratio", "found_optimum", "depth", "two_qubit_gates", "runtime_s"]
    summary = mean_std(raw, ["config", "p"], value_cols)

    section("Mean over seeds (std in *_std columns)")
    print(summary.set_index(["config", "p"])[
        ["p_optimal", "p_optimal_std", "p_feasible", "approx_ratio_given_feasible",
         "found_optimum", "two_qubit_gates"]].to_string(float_format="{:.3f}".format))
    save_table(raw, "qaoa_depth_raw.csv")
    save_table(summary, "qaoa_depth_summary.csv")

    uniform_feasible = 1.0 / landscape.feasible.sum()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    panels = [("p_optimal", "Probability a single shot is optimal", "P(optimal)"),
              ("approx_ratio_given_feasible", "Portfolio quality, given a valid portfolio",
               "Approximation ratio"),
              ("two_qubit_gates", "Circuit cost", "Two-qubit gates")]
    for ax, (column, title, ylabel) in zip(axes, panels):
        for color, (name, _) in zip(SERIES, CONFIGS):
            part = summary[summary["config"] == name].sort_values("p")
            errorband(ax, part["p"], part[column],
                      part.get(f"{column}_std") if column != "two_qubit_gates" else None,
                      color, name)
        label_plot(ax, title, "QAOA depth p", ylabel)
    axes[0].axhline(uniform_feasible, color=INK_2, lw=1, ls="--")
    axes[0].text(args.max_depth, uniform_feasible, "random valid portfolio", color=INK_2,
                 fontsize=8, va="bottom", ha="right")
    legend(axes[0], loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "qaoa_depth.png", dpi=160)
    print(f"Saved figure results/figures/qaoa_depth.png")


if __name__ == "__main__":
    main()
