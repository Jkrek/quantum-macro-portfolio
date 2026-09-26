"""V0.4: what happens as the investment universe grows?

Grows the universe from 5 to N ETFs (one qubit per asset) and tracks, for the
exact solver, simulated annealing and QAOA:

    asset count -> qubit count -> circuit size -> runtime -> solution quality

The classical baselines are the point. Brute force is exponential but its
constant is tiny, so for any universe that fits on a simulator it wins outright;
the interesting question is whether QAOA's *solution quality* holds up as the
search space grows, since that is what would matter on real hardware.

Usage:
    python experiments/scaling_analysis.py --max-assets 12 --k 3
"""

import argparse
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from _common import (
    FIGURES, INK_2, NEUTRAL, SERIES, label_plot, legend, load_problem, np, pd, plt,
    save_table, section,
)

from qmp.evaluation.solvers import approximation_ratio, distribution_quality
from qmp.optimization.classical_solver import brute_force, enumerate_landscape, simulated_annealing
from qmp.optimization.qaoa import run_qaoa


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--min-assets", type=int, default=5)
    parser.add_argument("--max-assets", type=int, default=12)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--risk-aversion", type=float, default=2.0)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--maxiter", type=int, default=250)
    args = parser.parse_args()

    section(f"Scaling sweep: {args.min_assets}..{args.max_assets} assets, K={args.k}, "
            f"QAOA depth p={args.depth}")
    rows = []
    for n in range(args.min_assets, args.max_assets + 1):
        qubo, _, _ = load_problem(n, args.k, args.risk_aversion)
        landscape = enumerate_landscape(qubo)
        exact = brute_force(qubo)
        base = {"n_assets": n, "n_states": 2**n, "n_feasible": comb(n, args.k),
                "optimum": "+".join(qubo.selected(exact.x))}

        for seed in range(args.seeds):
            sa = simulated_annealing(qubo, seed=seed)
            reads = sa.info["reads"]
            rows.append({**base, "solver": "simulated_annealing", "seed": seed,
                         "runtime_s": sa.runtime_s,
                         "p_optimal": float(np.isclose(sa.info["read_energies"], landscape.e_min).mean()),
                         "p_feasible": float(qubo.is_feasible(reads).mean()),
                         "best_ratio": approximation_ratio(sa.energy, landscape, True),
                         "found_optimum": float(np.isclose(sa.energy, landscape.e_min))})

            qaoa = run_qaoa(qubo, p=args.depth, mixer="xy_ring", objective="cvar",
                            init="interp", n_restarts=2, maxiter=args.maxiter, seed=seed)
            quality = distribution_quality(qaoa.probabilities, landscape, feasible_only=True)
            rows.append({**base, "solver": f"qaoa_xy_p{args.depth}", "seed": seed,
                         "runtime_s": qaoa.runtime_s,
                         "p_optimal": quality["p_optimal"],
                         "p_feasible": quality["p_feasible"],
                         "approx_ratio_given_feasible": quality["expected_approx_ratio"],
                         "best_ratio": approximation_ratio(qaoa.energy, landscape, True),
                         "found_optimum": float(np.isclose(qaoa.energy, landscape.e_min)),
                         **qaoa.circuit_stats})

        rows.append({**base, "solver": "brute_force", "seed": 0, "runtime_s": exact.runtime_s,
                     "p_optimal": 1.0, "p_feasible": 1.0, "best_ratio": 1.0, "found_optimum": 1.0})
        last = [r for r in rows if r["n_assets"] == n and r["solver"].startswith("qaoa")]
        print(f"  n={n:<3} feasible={comb(n, args.k):<5} optimum={base['optimum']:<24} "
              f"QAOA P(opt)={np.mean([r['p_optimal'] for r in last]):.3f} "
              f"(random={1 / comb(n, args.k):.3f})  {np.mean([r['runtime_s'] for r in last]):.1f}s", flush=True)

    raw = pd.DataFrame(rows)
    value_cols = ["runtime_s", "p_optimal", "p_feasible", "best_ratio", "found_optimum"]
    summary = raw.groupby(["solver", "n_assets"])[value_cols].mean().reset_index()
    section("Mean over seeds")
    print(summary.to_string(index=False, float_format="{:.4f}".format))
    save_table(raw, "scaling_analysis_raw.csv")
    save_table(summary, "scaling_analysis_summary.csv")

    solvers = list(summary["solver"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for color, solver in zip(SERIES, solvers):
        part = summary[summary["solver"] == solver].sort_values("n_assets")
        axes[0].plot(part["n_assets"], part["runtime_s"], color=color, lw=2, marker="o", ms=5, label=solver)
        if solver != "brute_force":
            axes[1].plot(part["n_assets"], part["p_optimal"], color=color, lw=2, marker="o", ms=5, label=solver)
            axes[2].plot(part["n_assets"], part["found_optimum"], color=color, lw=2, marker="o", ms=5, label=solver)
    ns = sorted(summary["n_assets"].unique())
    axes[1].plot(ns, [1 / comb(n, args.k) for n in ns], color=NEUTRAL, lw=2, ls="--",
                 label="random valid portfolio")
    axes[0].set_yscale("log")
    label_plot(axes[0], "Time to solve", "Assets (= qubits)", "Seconds (log scale)")
    label_plot(axes[1], "Probability a single sample is optimal", "Assets (= qubits)", "P(optimal)")
    label_plot(axes[2], "Runs whose best sample was optimal", "Assets (= qubits)", "Fraction of runs")
    legend(axes[0], loc="upper left")
    legend(axes[1], loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES / "scaling_analysis.png", dpi=160)
    print("Saved figure results/figures/scaling_analysis.png")


if __name__ == "__main__":
    main()
