"""
Experiment 1: Baseline endogenous storage-option equilibrium computation.

Computes f(x) as fixed point of the endogenous storage-option operator using
monotone finite differences, policy iteration, and asymptotic Robin BC.
Reproduces baseline equilibrium curve, storage premium, selling threshold,
and outer fixed-point convergence diagnostics.
"""
from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from src.diagnostics import run_diagnostics
from src.fixed_point import solve_equilibrium
from src.grid import Grid, make_baseline_grid, normalized_grid, fundamental_on_grid
from src.plotting import (
    plot_equilibrium_baseline,
    plot_outer_iterates,
    plot_residuals,
)
from src.primitives import (
    BASELINE_PARAMS,
    ModelParams,
    normalized_state,
    robin_exponent,
)

RESULTS_DIR = Path("results/exp_1")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_exp1(
    params: ModelParams = BASELINE_PARAMS,
    n_nodes: int = 1601,
    tol_outer: float = 1e-10,
) -> dict:
    """
    Run the baseline equilibrium computation experiment.

    Parameters
    ----------
    params : ModelParams — baseline economic parameters
    n_nodes : number of grid nodes (default 1601 → Delta_x = 0.01)
    tol_outer : outer fixed-point tolerance

    Returns
    -------
    dict with all key diagnostics and arrays
    """
    print("=" * 60)
    print("EXP 1: Baseline Equilibrium Computation")
    print("=" * 60)
    print(f"Parameters: {params}")
    print(f"Grid: N+1={n_nodes}, X_max={4*params.scale:.2f}, dx={4*params.scale/(n_nodes-1):.4f}")

    grid = make_baseline_grid(params, n_nodes)
    xi_minus = robin_exponent(params)
    print(f"Robin exponent xi_- = {xi_minus:.6f}")

    # Solve equilibrium
    print("\nSolving outer fixed-point iteration ...")
    result = solve_equilibrium(
        params=params,
        grid=grid,
        tol_outer=tol_outer,
        save_iterates=[0, 1, 2, 4, 8],
        bc_type="robin",
    )

    print(f"\nConverged: {result.converged} in {result.outer_iters} outer iterations")
    print(f"Final residual: {result.residuals[-1]:.2e}")
    print(f"Selling threshold: x* = {result.x_star:.4f}, y* = {result.y_star:.6f}")
    print(f"Threshold price: p* = {result.p_star:.6f}, p*/b = {result.p_star/params.b:.6f}")

    # Value at y=1 (x = b/a = 4)
    x_at_y1 = params.b / params.a
    idx_y1 = int(round(x_at_y1 / grid.dx))
    f_at_y1 = result.f[idx_y1]
    premium_at_y1 = result.normalized_premium[idx_y1]
    print(f"\nAt y=1 (x={x_at_y1:.2f}):")
    print(f"  f(y=1) = {f_at_y1:.6f}, f/b = {f_at_y1/params.b:.6f}")
    print(f"  Normalized premium = {premium_at_y1:.6f}")

    # Paper targets:
    print("\n--- Paper targets ---")
    print("  x* ≈ 0.18–0.19, y* ≈ 0.045–0.0475, p*/b ≈ 0.953–0.955")
    print("  f(y=1) ≈ 0.1499, norm. premium at y=1 ≈ 0.75")
    print("  Outer iterations ≈ 12")

    # Diagnostics
    diag = run_diagnostics(result)
    print("\n" + diag.report())

    # Residual ratios
    residuals = result.residuals
    ratios = [residuals[k] / residuals[k - 1] for k in range(1, len(residuals))]

    # Save arrays
    y = normalized_state(grid.x, params)
    data = {
        "x": grid.x,
        "y": y,
        "P": result.P,
        "f": result.f,
        "premium": result.premium,
        "normalized_premium": result.normalized_premium,
        "active_set": result.active_set.astype(float),
    }
    np.savez(RESULTS_DIR / "baseline_arrays.npz", **data)

    # Residual table
    res_table = pd.DataFrame({
        "k": list(range(1, len(residuals) + 1)),
        "R_k": residuals,
        "R_k_over_R_km1": [np.nan] + ratios,
    })
    res_table.to_csv(RESULTS_DIR / "residual_history.csv", index=False)
    print(f"\nResidual table:\n{res_table.to_string(index=False)}")

    # Selected iterate values at y=1
    iter_vals = {}
    for label, h in result.iterates.items():
        iter_vals[str(label)] = float(h[idx_y1] / params.b)

    # Summary metrics
    metrics = {
        "x_star": float(result.x_star),
        "y_star": float(result.y_star),
        "p_star_over_b": float(result.p_star / params.b),
        "f_at_y1": float(f_at_y1),
        "normalized_premium_at_y1": float(premium_at_y1),
        "outer_iters": int(result.outer_iters),
        "final_residual": float(residuals[-1]),
        "converged": bool(result.converged),
        "xi_minus": float(xi_minus),
        "all_diagnostics_ok": bool(diag.all_ok),
        "estimated_lipschitz": float(diag.estimated_lipschitz),
        "timestamp": datetime.now().isoformat(),
        "params": {
            "a": params.a, "b": params.b, "r": params.r,
            "delta": params.delta, "m": params.m, "sigma": params.sigma,
        },
        "grid": {"n_nodes": n_nodes, "X_max": float(grid.X_max), "dx": float(grid.dx)},
    }
    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Plots
    print("\nGenerating plots ...")
    plot_equilibrium_baseline(result, RESULTS_DIR / "baseline_equilibrium.png")
    plot_outer_iterates(result, RESULTS_DIR / "outer_iterates.png")
    plot_residuals(residuals, RESULTS_DIR / "residuals.png")

    print(f"\nAll outputs saved to {RESULTS_DIR}/")
    return metrics


if __name__ == "__main__":
    metrics = run_exp1()
