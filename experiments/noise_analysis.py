"""V0.4: how fast does hardware noise destroy the portfolio solution?

Parameters are trained on an ideal simulator and then *executed* under noise,
which is how variational parameters are normally deployed, and which separates
noise's effect on the output distribution from its effect on the optimizer.

Two things are measured as gate error rises:
  * P(optimal) — does the best portfolio still come out?
  * P(valid)   — does the XY mixer's "exactly K assets by construction"
                 guarantee survive? It only holds for noiseless gates: a
                 depolarizing error can kick the state out of the subspace,
                 so a hard constraint is only hard on an ideal device.

Usage:
    python experiments/noise_analysis.py --shots 8192
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from _common import (
    FIGURES, INK_2, SERIES, label_plot, legend, load_problem, np, pd, plt, save_table, section,
)

from qmp.evaluation.solvers import distribution_quality
from qmp.optimization.classical_solver import enumerate_landscape
from qmp.optimization.qaoa import run_qaoa, sample_distribution
from qmp.quantum.noise import depolarizing_noise_model, thermal_noise_model

CONFIGS = [
    ("penalty + expectation, p=2", dict(mixer="x", objective="expectation"), 2),
    ("XY ring + CVaR, p=1", dict(mixer="xy_ring", objective="cvar"), 1),
    ("XY ring + CVaR, p=2", dict(mixer="xy_ring", objective="cvar"), 2),
    ("XY ring + CVaR, p=4", dict(mixer="xy_ring", objective="cvar"), 4),
]
ERROR_RATES = [0.0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-assets", type=int, default=5)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--risk-aversion", type=float, default=2.0)
    parser.add_argument("--shots", type=int, default=8192)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--readout-error", type=float, default=0.0)
    parser.add_argument("--maxiter", type=int, default=400)
    args = parser.parse_args()

    qubo, _, _ = load_problem(args.n_assets, args.k, args.risk_aversion)
    landscape = enumerate_landscape(qubo)
    section(f"Noise sweep: {args.n_assets} assets, K={args.k}, {args.shots} shots per point\n"
            f"Angles trained noiselessly, then executed under each noise model.")

    rows = []
    for name, config, p in CONFIGS:
        trained = run_qaoa(qubo, p=p, init="interp", n_restarts=3, maxiter=args.maxiter,
                           seed=0, **config)
        for rate in ERROR_RATES:
            model = (None if rate == 0 and args.readout_error == 0 else
                     depolarizing_noise_model(two_qubit_error=rate, readout_error=args.readout_error))
            for seed in range(args.seeds):
                probs = sample_distribution(qubo, trained.gammas, trained.betas,
                                            mixer=config["mixer"], shots=args.shots,
                                            noise_model=model, seed=seed)
                quality = distribution_quality(probs, landscape, feasible_only=True)
                rows.append({"config": name, "p": p, "two_qubit_error": rate, "seed": seed,
                             "p_optimal": quality["p_optimal"],
                             "p_feasible": quality["p_feasible"],
                             "approx_ratio_given_feasible": quality["expected_approx_ratio"],
                             "two_qubit_gates": trained.circuit_stats["two_qubit_gates"]})
            print(f"  {name:<28} err={rate:<7.4f} P(opt)={np.mean([r['p_optimal'] for r in rows[-args.seeds:]]):.3f}"
                  f"  P(valid)={np.mean([r['p_feasible'] for r in rows[-args.seeds:]]):.3f}", flush=True)

    raw = pd.DataFrame(rows)
    summary = raw.groupby(["config", "two_qubit_error"])[
        ["p_optimal", "p_feasible", "approx_ratio_given_feasible", "two_qubit_gates"]].mean().reset_index()
    section("Mean over seeds")
    print(summary.to_string(index=False, float_format="{:.4f}".format))
    save_table(raw, "noise_analysis_raw.csv")
    save_table(summary, "noise_analysis_summary.csv")

    # A second, physically-motivated model: finite coherence time vs circuit depth.
    thermal_rows = []
    for name, config, p in CONFIGS:
        trained = run_qaoa(qubo, p=p, init="interp", n_restarts=3, maxiter=args.maxiter,
                           seed=0, **config)
        for t1 in (200.0, 100.0, 50.0, 20.0):
            model = thermal_noise_model(t1_us=t1, t2_us=0.8 * t1)
            probs = sample_distribution(qubo, trained.gammas, trained.betas,
                                        mixer=config["mixer"], shots=args.shots,
                                        noise_model=model, seed=0)
            quality = distribution_quality(probs, landscape, feasible_only=True)
            thermal_rows.append({"config": name, "T1_us": t1, "T2_us": 0.8 * t1,
                                 **{key: quality[key] for key in
                                    ("p_optimal", "p_feasible", "expected_approx_ratio")}})
    thermal = pd.DataFrame(thermal_rows)
    section("Thermal relaxation (T2 = 0.8 x T1), gates 35 ns / 300 ns")
    print(thermal.to_string(index=False, float_format="{:.4f}".format))
    save_table(thermal, "noise_thermal.csv")

    x = np.arange(len(ERROR_RATES))
    labels = [f"{r:.2%}".rstrip("0").rstrip(".") if r else "0" for r in ERROR_RATES]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
    for color, (name, _, _) in zip(SERIES, CONFIGS):
        part = summary[summary["config"] == name]
        axes[0].plot(x, part["p_optimal"], color=color, lw=2, marker="o", ms=5, label=name)
        axes[1].plot(x, part["p_feasible"], color=color, lw=2, marker="o", ms=5, label=name)
    label_plot(axes[0], "Probability a single shot is optimal", "Two-qubit gate error rate", "P(optimal)")
    label_plot(axes[1], "Probability a shot is a valid K-asset portfolio",
               "Two-qubit gate error rate", "P(valid)")
    for ax in axes:
        ax.set_xticks(x, labels)
    uniform = 1.0 / landscape.feasible.sum()
    axes[0].axhline(uniform, color=INK_2, lw=1, ls="--")
    axes[0].text(x[-1], uniform, "random valid portfolio", color=INK_2, fontsize=8,
                 va="bottom", ha="right")
    legend(axes[0], loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES / "noise_analysis.png", dpi=160)
    print("Saved figure results/figures/noise_analysis.png")


if __name__ == "__main__":
    main()
