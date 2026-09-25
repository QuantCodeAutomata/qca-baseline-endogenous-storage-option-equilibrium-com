"""
Experiment 4: Comparative statics of equilibrium price, threshold, and storage premium.

Solves equilibrium under variations in r, delta, m, and sigma.
Produces one-at-a-time table, volatility curves, extended volatility study,
and r-delta threshold heatmap.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.fixed_point import solve_equilibrium, EquilibriumResult
from src.grid import Grid
from src.plotting import (
    plot_comparative_statics,
    plot_volatility_extended,
    plot_rdelta_heatmap,
)
from src.primitives import ModelParams, normalized_state, BASELINE_PARAMS

RESULTS_DIR = Path("results/exp_4")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def solve_one(params: ModelParams, n_nodes: int = 1601,
              tol_outer: float = 1e-10) -> EquilibriumResult:
    """Solve equilibrium for a given parameter set."""
    X_max = 4.0 * params.scale
    N = n_nodes - 1
    grid = Grid(N=N, X_max=X_max)
    return solve_equilibrium(params, grid, tol_outer=tol_outer,
                              save_iterates=[], bc_type="robin")


def extract_metrics(result: EquilibriumResult, params: ModelParams) -> dict:
    """Extract key metrics from equilibrium result."""
    # Premium at y=1 (x = b/a)
    x_at_y1 = params.b / params.a
    dx = result.grid.dx
    idx_y1 = int(round(x_at_y1 / dx))
    idx_y1 = min(idx_y1, result.grid.N)

    premium_at_y1 = float(result.normalized_premium[idx_y1])
    f_at_y1 = float(result.f[idx_y1])

    return {
        "x_star": float(result.x_star),
        "y_star": float(result.y_star),
        "p_star_over_b": float(result.p_star / params.b),
        "premium_at_y1": premium_at_y1,
        "f_at_y1": f_at_y1,
        "outer_iters": int(result.outer_iters),
        "converged": bool(result.converged),
    }


def run_exp4(tol_outer: float = 1e-10, n_nodes: int = 1601) -> dict:
    """
    Run the full comparative statics experiment.

    Returns
    -------
    dict with all comparative statics results
    """
    print("=" * 60)
    print("EXP 4: Comparative Statics")
    print("=" * 60)

    # ---- One-at-a-time comparative statics ----
    param_grid = {
        "r": ([0.02, 0.05, 0.10], "r", {"delta": 0.15, "m": 0.0, "sigma": 0.25}),
        "delta": ([0.08, 0.15, 0.25], "delta", {"r": 0.05, "m": 0.0, "sigma": 0.25}),
        "m": ([-0.05, 0.0, 0.05], "m", {"r": 0.05, "delta": 0.15, "sigma": 0.25}),
        "sigma": ([0.10, 0.25, 0.50], "sigma", {"r": 0.05, "delta": 0.15, "m": 0.0}),
    }

    oat_rows = []
    print("\n--- One-at-a-time comparative statics ---")

    for param_name, (values, key, fixed) in param_grid.items():
        print(f"\nVarying {param_name}: {values}")
        curves_norm_f = {}
        curves_premium = {}

        for val in values:
            kwargs = {"a": 0.05, "b": 0.20, **fixed, key: val}
            params = ModelParams(**kwargs)
            print(f"  Solving {param_name}={val} ...", end=" ", flush=True)
            result = solve_one(params, n_nodes=n_nodes, tol_outer=tol_outer)
            m = extract_metrics(result, params)
            print(f"y*={m['y_star']:.4f}, premium(y=1)={m['premium_at_y1']:.4f}, "
                  f"iters={m['outer_iters']}")

            row = {
                "varied_param": param_name,
                "param_value": val,
                **{k: fixed.get(k, val if k == key else None) for k in ["r", "delta", "m", "sigma"]},
                **m,
            }
            if param_name == "r":
                row["r"] = val
            elif param_name == "delta":
                row["delta"] = val
            elif param_name == "m":
                row["m"] = val
            else:
                row["sigma"] = val
            oat_rows.append(row)

            # Collect normalized curves for plotting
            y = normalized_state(result.grid.x, params)
            label = f"{param_name}={val}"
            curves_norm_f[label] = result.normalized_f
            curves_premium[label] = result.normalized_premium

        # Plot for this parameter
        y_base = normalized_state(
            Grid(N=n_nodes - 1, X_max=4 * 0.2 / 0.05).x, BASELINE_PARAMS
        )
        # Use first result as reference y axis (all share same normalized domain)
        first_result_y = next(iter(curves_norm_f.values()))
        y_ax = np.linspace(0, 4, len(first_result_y))
        plot_comparative_statics(
            y_ax, curves_norm_f,
            xlabel=r"$y=ax/b$", ylabel="f/b",
            title=f"CS: varying {param_name}",
            save_path=RESULTS_DIR / f"cs_{param_name}_f.png",
        )
        plot_comparative_statics(
            y_ax, curves_premium,
            xlabel=r"$y=ax/b$", ylabel="(f-P)/b",
            title=f"CS: varying {param_name} — premium",
            save_path=RESULTS_DIR / f"cs_{param_name}_premium.png",
        )

    df_oat = pd.DataFrame(oat_rows)
    df_oat.to_csv(RESULTS_DIR / "comparative_statics_table.csv", index=False)
    print("\n=== One-at-a-time Table ===")
    print(df_oat[["varied_param", "param_value", "y_star", "p_star_over_b",
                  "premium_at_y1", "outer_iters"]].to_string(index=False))

    # ---- Extended volatility study ----
    print("\n--- Extended volatility study ---")
    sigma_ext = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75]
    ext_rows = []
    ext_sigmas = []
    ext_premiums = []
    ext_thresholds = []

    for sig in sigma_ext:
        params = ModelParams(a=0.05, b=0.20, r=0.05, delta=0.15, m=0.0, sigma=sig)
        print(f"  sigma={sig} ...", end=" ", flush=True)
        result = solve_one(params, n_nodes=n_nodes, tol_outer=tol_outer)
        m = extract_metrics(result, params)
        print(f"y*={m['y_star']:.4f}, premium(y=1)={m['premium_at_y1']:.4f}")
        ext_rows.append({"sigma": sig, **m})
        ext_sigmas.append(sig)
        ext_premiums.append(m["premium_at_y1"])
        ext_thresholds.append(m["y_star"])

    df_ext = pd.DataFrame(ext_rows)
    df_ext.to_csv(RESULTS_DIR / "extended_volatility.csv", index=False)
    print("\n=== Extended Volatility ===")
    print(df_ext[["sigma", "y_star", "premium_at_y1"]].to_string(index=False))
    print("\n--- Paper targets ---")
    print("  sigma=0.05: premium ≈ 0.7443; sigma=0.75: premium ≈ 0.7913")

    plot_volatility_extended(ext_sigmas, ext_premiums, ext_thresholds,
                              RESULTS_DIR / "extended_volatility.png")

    # ---- r-delta surface/heatmap ----
    print("\n--- r-delta surface ---")
    r_vals = np.array([0.02, 0.04, 0.06, 0.08, 0.10])
    delta_vals = np.array([0.08, 0.12, 0.15, 0.20, 0.25])
    threshold_surface = np.zeros((len(r_vals), len(delta_vals)))

    for i, r in enumerate(r_vals):
        for j, delta in enumerate(delta_vals):
            if 0.0 <= r + delta:  # existence condition: m=0 <= r+delta (always true here)
                params = ModelParams(a=0.05, b=0.20, r=r, delta=delta, m=0.0, sigma=0.25)
                print(f"  r={r:.2f}, delta={delta:.2f} ...", end=" ", flush=True)
                result = solve_one(params, n_nodes=n_nodes, tol_outer=tol_outer)
                threshold_surface[i, j] = result.y_star
                print(f"y*={result.y_star:.4f}")

    np.savez(RESULTS_DIR / "rdelta_surface.npz",
             r_vals=r_vals, delta_vals=delta_vals, threshold_surface=threshold_surface)

    df_surf = pd.DataFrame(threshold_surface, index=[f"r={r:.2f}" for r in r_vals],
                           columns=[f"delta={d:.2f}" for d in delta_vals])
    df_surf.to_csv(RESULTS_DIR / "rdelta_threshold_surface.csv")
    print("\nr-delta threshold surface (y*):\n", df_surf.to_string())

    plot_rdelta_heatmap(r_vals, delta_vals, threshold_surface,
                        RESULTS_DIR / "rdelta_heatmap.png")

    metrics = {
        "oat_table": df_oat.to_dict(orient="records"),
        "extended_volatility": df_ext.to_dict(orient="records"),
        "rdelta_surface": {
            "r_vals": list(r_vals),
            "delta_vals": list(delta_vals),
            "threshold_surface": threshold_surface.tolist(),
        },
    }
    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    print(f"\nAll outputs saved to {RESULTS_DIR}/")
    return metrics


if __name__ == "__main__":
    metrics = run_exp4()
