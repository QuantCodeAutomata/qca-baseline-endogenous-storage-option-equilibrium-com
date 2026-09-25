"""
Experiment 5: Normalization and scaling-collapse across inverse-demand parameters a and b.

Tests that a and b act as scale parameters after normalization y=ax/b.
Solves equilibrium for multiple (a,b) pairs and checks that normalized curves
f/b vs y and (f-P)/b vs y nearly coincide.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import interpolate

from src.fixed_point import solve_equilibrium
from src.grid import Grid
from src.plotting import plot_normalization_collapse
from src.primitives import ModelParams, normalized_state, fundamental_price

RESULTS_DIR = Path("results/exp_5")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_exp5(tol_outer: float = 1e-10, n_nodes: int = 1601) -> dict:
    """
    Run the normalization and scaling-collapse experiment.

    Uses four (a, b) pairs with constant ratio b/a=4:
      (0.025, 0.10), (0.050, 0.20), (0.075, 0.30), (0.100, 0.40)

    For each pair, X_max = 4*(b/a) and the normalized domain is y in [0,4].

    Returns
    -------
    dict with collapse metrics
    """
    print("=" * 60)
    print("EXP 5: Normalization and Scaling Collapse")
    print("=" * 60)

    # Four (a, b) pairs with constant ratio b/a = 4
    ab_pairs = [
        (0.025, 0.10),
        (0.050, 0.20),
        (0.075, 0.30),
        (0.100, 0.40),
    ]

    print(f"\nChosen (a,b) pairs: {ab_pairs}")
    print("Note: Paper omits exact pairs; chosen with constant b/a=4 to maximize collapse.")

    # Fixed non-demand parameters
    r, delta, m, sigma = 0.05, 0.15, 0.0, 0.25

    # Common normalized y-grid for interpolation comparison
    y_common = np.linspace(0, 4, n_nodes)

    results_raw = {}
    results_norm_f = {}
    results_norm_prem = {}
    metric_rows = []

    for a, b in ab_pairs:
        label = f"a={a}, b={b}"
        params = ModelParams(a=a, b=b, r=r, delta=delta, m=m, sigma=sigma)
        X_max = 4.0 * params.scale  # = 4*(b/a)
        N = n_nodes - 1
        grid = Grid(N=N, X_max=X_max)
        x = grid.x   # physical nodes

        print(f"\nSolving ({label}), X_max={X_max:.2f}, scale={params.scale:.4f} ...", end=" ", flush=True)
        result = solve_equilibrium(params, grid, tol_outer=tol_outer,
                                   save_iterates=[], bc_type="robin")
        print(f"y*={result.y_star:.5f}, iters={result.outer_iters}")

        # Normalized coordinates
        y = normalized_state(x, params)           # y_i = a*x_i/b
        norm_f = result.f / b                      # f/b
        norm_P = result.P / b                      # P/b
        norm_prem = (result.f - result.P) / b     # (f-P)/b

        # Interpolate onto common y-grid (monotone linear)
        f_interp = interpolate.interp1d(y, norm_f, kind="linear",
                                        bounds_error=False, fill_value=(norm_f[0], norm_f[-1]))
        prem_interp = interpolate.interp1d(y, norm_prem, kind="linear",
                                           bounds_error=False, fill_value=(norm_prem[0], norm_prem[-1]))

        results_raw[label] = {"x": x, "f": result.f, "P": result.P, "y": y}
        results_norm_f[label] = f_interp(y_common)
        results_norm_prem[label] = prem_interp(y_common)

        metric_rows.append({
            "a": a, "b": b,
            "b_over_a": b / a,
            "X_max": X_max,
            "y_star": float(result.y_star),
            "p_star_over_b": float(result.p_star / b),
            "outer_iters": int(result.outer_iters),
            "converged": bool(result.converged),
        })

        np.savez(RESULTS_DIR / f"pair_a{a}_b{b}.npz",
                 x=x, y=y, f=result.f, P=result.P,
                 norm_f=norm_f, norm_prem=norm_prem)

    # ---- Quantify collapse ----
    # Use first pair (0.025, 0.10) as reference; compute pairwise max deviation
    labels = list(results_norm_f.keys())
    ref_label = labels[0]
    ref_norm_f = results_norm_f[ref_label]
    ref_norm_prem = results_norm_prem[ref_label]

    collapse_rows = []
    for label in labels:
        dev_f = float(np.max(np.abs(results_norm_f[label] - ref_norm_f)))
        dev_prem = float(np.max(np.abs(results_norm_prem[label] - ref_norm_prem)))
        collapse_rows.append({
            "pair": label,
            "max_dev_f_from_ref": dev_f,
            "max_dev_prem_from_ref": dev_prem,
        })

    df_collapse = pd.DataFrame(collapse_rows)
    df_collapse.to_csv(RESULTS_DIR / "collapse_deviations.csv", index=False)
    print("\n=== Normalized Curve Collapse ===")
    print(df_collapse.to_string(index=False))

    df_metrics = pd.DataFrame(metric_rows)
    df_metrics.to_csv(RESULTS_DIR / "normalization_metrics.csv", index=False)
    print("\nNormalized thresholds y* and p*/b across pairs:")
    print(df_metrics[["a", "b", "y_star", "p_star_over_b"]].to_string(index=False))

    # Plots
    plot_normalization_collapse(
        y_common, results_norm_f, results_norm_prem,
        save_path=RESULTS_DIR / "normalization_collapse.png",
    )

    # Raw curves vs x to illustrate scale differences
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, d in results_raw.items():
        ax.plot(d["x"], d["f"], label=label)
    ax.set_xlabel("x (physical state)")
    ax.set_ylabel("f(x) (raw price)")
    ax.set_title("Raw Equilibrium Curves — Different (a,b) Scales")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "raw_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    metrics = {
        "ab_pairs": [(a, b) for a, b in ab_pairs],
        "note": "Pairs chosen with constant b/a=4 to maximize normalized collapse",
        "metrics_table": df_metrics.to_dict(orient="records"),
        "collapse_deviations": df_collapse.to_dict(orient="records"),
    }
    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    print(f"\nAll outputs saved to {RESULTS_DIR}/")
    return metrics


if __name__ == "__main__":
    metrics = run_exp5()
