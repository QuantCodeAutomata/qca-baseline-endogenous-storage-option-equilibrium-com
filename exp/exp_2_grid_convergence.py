"""
Experiment 2: Spatial grid-convergence study for the equilibrium obstacle solver.

Compares equilibrium solutions on 201, 401, 801, 1601 grid points using the
1601-point solution as reference. Quantifies L-infinity errors, empirical order
of convergence, threshold stability, and outer iteration counts.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.fixed_point import solve_equilibrium
from src.grid import Grid
from src.plotting import plot_grid_convergence
from src.primitives import BASELINE_PARAMS, ModelParams

RESULTS_DIR = Path("results/exp_2")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_exp2(
    params: ModelParams = BASELINE_PARAMS,
    tol_outer: float = 1e-10,
) -> pd.DataFrame:
    """
    Run grid convergence study for 4 nested grids.

    Returns
    -------
    pd.DataFrame with convergence table
    """
    print("=" * 60)
    print("EXP 2: Spatial Grid-Convergence Study")
    print("=" * 60)

    grid_sizes = [201, 401, 801, 1601]
    X_max = 4.0 * params.scale   # = 16

    results = {}

    # Solve on all grids
    for n_nodes in grid_sizes:
        N = n_nodes - 1
        dx = X_max / N
        grid = Grid(N=N, X_max=X_max)
        print(f"\n--- Grid: N+1={n_nodes}, Δx={dx:.4f} ---")

        result = solve_equilibrium(
            params=params,
            grid=grid,
            tol_outer=tol_outer,
            save_iterates=[],
            bc_type="robin",
        )

        print(f"  Converged: {result.converged}, outer iters: {result.outer_iters}")
        print(f"  x* = {result.x_star:.4f}, y* = {result.y_star:.6f}")
        print(f"  Final residual: {result.residuals[-1]:.2e}")

        results[n_nodes] = {
            "result": result,
            "grid": grid,
            "dx": dx,
        }

        np.savez(RESULTS_DIR / f"grid_{n_nodes}.npz",
                 x=grid.x, f=result.f, P=result.P,
                 active_set=result.active_set.astype(float),
                 residuals=np.array(result.residuals))

    # Use 1601-point solution as reference
    ref_n = 1601
    ref = results[ref_n]
    ref_f = ref["result"].f
    ref_x = ref["grid"].x   # length 1601

    # Stride factors for nested subsampling
    strides = {201: 8, 401: 4, 801: 2, 1601: 1}

    table_rows = []
    errors = []
    dx_vals = []

    for n_nodes in grid_sizes:
        dx = results[n_nodes]["dx"]
        res = results[n_nodes]["result"]
        grid_g = results[n_nodes]["grid"]

        if n_nodes == ref_n:
            err = 0.0
        else:
            stride = strides[n_nodes]
            # Compare on common nested nodes
            ref_on_common = ref_f[::stride]  # every stride-th node of ref
            f_g = res.f                       # coarse solution on its own grid
            # Both have the same number of points (n_nodes) after striding ref
            assert len(ref_on_common) == n_nodes, (
                f"Expected {n_nodes} points but got {len(ref_on_common)}"
            )
            err = float(np.max(np.abs(f_g - ref_on_common)))

        errors.append(err)
        dx_vals.append(dx)

        table_rows.append({
            "grid_points": n_nodes,
            "delta_x": dx,
            "L_inf_error": err,
            "EOC": np.nan,
            "x_star": float(res.x_star),
            "y_star": float(res.y_star),
            "p_star_over_b": float(res.p_star / params.b),
            "outer_iters": int(res.outer_iters),
            "final_residual": float(res.residuals[-1]),
        })

    # Compute EOC for coarse grids
    for i in range(1, len(table_rows)):
        err_coarse = errors[i - 1]
        err_fine = errors[i]
        dx_coarse = dx_vals[i - 1]
        dx_fine = dx_vals[i]
        if err_coarse > 0 and err_fine > 0:
            eoc = np.log(err_coarse / err_fine) / np.log(dx_coarse / dx_fine)
        else:
            eoc = np.nan
        table_rows[i]["EOC"] = float(eoc)

    # Reference row has no error or EOC
    table_rows[-1]["L_inf_error"] = 0.0
    table_rows[-1]["EOC"] = np.nan

    df = pd.DataFrame(table_rows)
    df.to_csv(RESULTS_DIR / "convergence_table.csv", index=False)
    print("\n=== Grid Convergence Table ===")
    print(df.to_string(index=False))

    # Paper targets
    print("\n--- Paper targets ---")
    print("  201 pts: error ≈ 7.20e-4, x*=0.16, iters≈15")
    print("  401 pts: error ≈ 3.06e-4, EOC≈1.23, x*=0.16, iters≈13")
    print("  801 pts: error ≈ 1.01e-4, EOC≈1.60, x*=0.18, iters≈13")
    print("  1601 pts: reference, x*=0.18, iters≈12")

    # Log-log convergence plot (exclude reference)
    dx_plot = [dx_vals[i] for i in range(len(grid_sizes) - 1)]
    err_plot = [errors[i] for i in range(len(grid_sizes) - 1)]
    plot_grid_convergence(dx_plot, err_plot, RESULTS_DIR / "convergence_plot.png")

    metrics = {
        "convergence_table": df.to_dict(orient="records"),
        "note": "1601-point solution used as reference; errors are L-inf on nested common nodes",
    }
    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    print(f"\nAll outputs saved to {RESULTS_DIR}/")
    return df


if __name__ == "__main__":
    df = run_exp2()
