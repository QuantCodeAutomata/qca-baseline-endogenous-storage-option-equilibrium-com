"""
Experiment 3: Far-field boundary-condition sensitivity.

Compares Robin vs zero-Dirichlet upper boundary treatment on a truncated domain,
benchmarked against a large-domain Robin reference. Demonstrates that the
asymptotic Robin BC dramatically reduces right-tail truncation bias.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.fixed_point import solve_equilibrium
from src.grid import Grid
from src.plotting import plot_boundary_comparison
from src.primitives import BASELINE_PARAMS, ModelParams, normalized_state

RESULTS_DIR = Path("results/exp_3")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_exp3(
    params: ModelParams = BASELINE_PARAMS,
    tol_outer: float = 1e-10,
) -> dict:
    """
    Run boundary-condition sensitivity experiment.

    Solves three equilibria:
      1. Large domain [0,16], Robin BC, 1601 nodes (reference)
      2. Small domain [0, 8], Robin BC, 801 nodes
      3. Small domain [0, 8], Dirichlet=0 BC, 801 nodes

    Returns
    -------
    dict with comparison metrics
    """
    print("=" * 60)
    print("EXP 3: Far-Field Boundary Condition Sensitivity")
    print("=" * 60)

    dx = 0.01   # Keep same spatial step across all runs

    # ---- Run 1: Large-domain Robin reference ----
    X_max_large = 4.0 * params.scale   # 16
    N_large = int(round(X_max_large / dx))
    grid_large = Grid(N=N_large, X_max=X_max_large)
    print(f"\n[1] Large-domain Robin: X_max={X_max_large}, N+1={N_large+1}")
    res_large = solve_equilibrium(params, grid_large, tol_outer=tol_outer, bc_type="robin")
    print(f"    Converged: {res_large.converged}, iters: {res_large.outer_iters}, "
          f"x*={res_large.x_star:.4f}")

    # ---- Run 2: Small-domain Robin ----
    X_max_small = 2.0 * params.scale   # 8
    N_small = int(round(X_max_small / dx))
    grid_small = Grid(N=N_small, X_max=X_max_small)
    print(f"\n[2] Small-domain Robin: X_max={X_max_small}, N+1={N_small+1}")
    res_small_robin = solve_equilibrium(params, grid_small, tol_outer=tol_outer, bc_type="robin")
    print(f"    Converged: {res_small_robin.converged}, iters: {res_small_robin.outer_iters}, "
          f"x*={res_small_robin.x_star:.4f}")

    # ---- Run 3: Small-domain Dirichlet=0 ----
    print(f"\n[3] Small-domain Dirichlet=0: X_max={X_max_small}, N+1={N_small+1}")
    res_small_dir = solve_equilibrium(params, grid_small, tol_outer=tol_outer,
                                      bc_type="dirichlet_zero")
    print(f"    Converged: {res_small_dir.converged}, iters: {res_small_dir.outer_iters}")

    # ---- Comparison on common interval [0, X_max_small] ----
    # The large-domain grid has nodes at 0, dx, 2*dx, ..., X_max_large
    # The small-domain grids have nodes at 0, dx, 2*dx, ..., X_max_small
    # Common nodes: 0, dx, ..., X_max_small → first N_small+1 nodes of large grid
    n_common = N_small + 1   # number of common nodes

    f_large_common = res_large.f[:n_common]
    f_small_robin_common = res_small_robin.f[:n_common]
    f_small_dir_common = res_small_dir.f[:n_common]

    y_common = normalized_state(grid_small.x, params)

    err_robin = np.abs(f_small_robin_common - f_large_common)
    err_dir = np.abs(f_small_dir_common - f_large_common)

    # Selected-point comparison at y=2 (x=8, last node of small domain)
    y2_idx = N_small  # last node of small domain = X_max_small = 8
    f_large_y2 = float(f_large_common[y2_idx])
    f_robin_y2 = float(f_small_robin_common[y2_idx])
    f_dir_y2 = float(f_small_dir_common[y2_idx])

    print(f"\n=== At y=2 (x={X_max_small:.1f}) ===")
    print(f"  Large Robin reference: {f_large_y2:.6f}")
    print(f"  Small Robin: {f_robin_y2:.6f}, error: {abs(f_robin_y2 - f_large_y2):.4e}")
    print(f"  Small Dirichlet=0: {f_dir_y2:.6f}, error: {abs(f_dir_y2 - f_large_y2):.4e}")

    print("\n--- Paper targets at y=2 ---")
    print("  Large Robin ref ≈ 0.135641")
    print("  Small Robin ≈ 0.134329, error ≈ 1.31e-3")
    print("  Small Dirichlet=0 ≈ 0, error ≈ 1.36e-1")

    # Comparison table
    comparison_points = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
    table_rows = []
    for y_val in comparison_points:
        x_val = y_val * params.b / params.a
        idx = int(round(x_val / dx))
        if idx > n_common - 1:
            continue
        table_rows.append({
            "y": y_val,
            "x": float(grid_small.x[idx]),
            "f_large_robin": float(f_large_common[idx]),
            "f_small_robin": float(f_small_robin_common[idx]),
            "f_small_dirichlet": float(f_small_dir_common[idx]),
            "err_robin": float(err_robin[idx]),
            "err_dirichlet": float(err_dir[idx]),
        })
    df_cmp = pd.DataFrame(table_rows)
    df_cmp.to_csv(RESULTS_DIR / "boundary_comparison_table.csv", index=False)
    print("\nBoundary comparison table:")
    print(df_cmp.to_string(index=False))

    # Save arrays
    np.savez(RESULTS_DIR / "boundary_arrays.npz",
             y_common=y_common,
             f_large_common=f_large_common,
             f_small_robin=f_small_robin_common,
             f_small_dirichlet=f_small_dir_common,
             err_robin=err_robin,
             err_dirichlet=err_dir)

    # Plot
    plot_boundary_comparison(
        y_common, f_large_common, f_small_robin_common, f_small_dir_common,
        b=params.b,
        save_path=RESULTS_DIR / "boundary_comparison.png",
    )

    metrics = {
        "at_y2": {
            "f_large_robin": f_large_y2,
            "f_small_robin": f_robin_y2,
            "f_small_dirichlet": f_dir_y2,
            "err_robin": abs(f_robin_y2 - f_large_y2),
            "err_dirichlet": abs(f_dir_y2 - f_large_y2),
        },
        "linf_error_robin": float(np.max(err_robin)),
        "linf_error_dirichlet": float(np.max(err_dir)),
        "outer_iters": {
            "large_robin": int(res_large.outer_iters),
            "small_robin": int(res_small_robin.outer_iters),
            "small_dirichlet": int(res_small_dir.outer_iters),
        },
    }
    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nAll outputs saved to {RESULTS_DIR}/")
    return metrics


if __name__ == "__main__":
    metrics = run_exp3()
