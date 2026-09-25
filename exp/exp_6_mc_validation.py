"""
Experiment 6: Monte Carlo first-passage validation of finite-difference equilibrium.

Cross-checks PDE equilibrium values using log-Euler simulation of the
equilibrium diffusion and first-passage stopping rule at x*.
Validates at x0 in {0.5, 1.0, 4.0, 8.0}.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.fixed_point import solve_equilibrium
from src.grid import Grid
from src.monte_carlo import (
    build_f_interpolator,
    mc_value_estimate,
)
from src.plotting import plot_mc_validation
from src.primitives import (
    BASELINE_PARAMS,
    ModelParams,
    normalized_state,
    robin_exponent,
    fundamental_price,
)

RESULTS_DIR = Path("results/exp_6")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_exp6(
    params: ModelParams = BASELINE_PARAMS,
    n_nodes: int = 1601,
    tol_outer: float = 1e-10,
    n_paths: int = 200_000,
    dt: float = 0.002,
    T_max: float = 60.0,
) -> pd.DataFrame:
    """
    Run Monte Carlo validation experiment.

    Parameters
    ----------
    params : ModelParams
    n_nodes : grid nodes for PDE solve
    tol_outer : outer fixed-point tolerance
    n_paths : MC paths per initial state
    dt : log-Euler time step
    T_max : maximum simulation horizon

    Returns
    -------
    pd.DataFrame with validation table
    """
    print("=" * 60)
    print("EXP 6: Monte Carlo Validation")
    print("=" * 60)
    print(f"MC settings: M={n_paths}, dt={dt}, T_max={T_max}")

    # ---- Step 1: Solve PDE equilibrium ----
    X_max = 4.0 * params.scale
    N = n_nodes - 1
    grid = Grid(N=N, X_max=X_max)
    print("\nSolving PDE equilibrium ...", end=" ", flush=True)
    result = solve_equilibrium(params, grid, tol_outer=tol_outer,
                               save_iterates=[], bc_type="robin")
    print(f"done. x*={result.x_star:.4f}, iters={result.outer_iters}")

    x_star = result.x_star
    p_star = result.p_star
    f_arr = result.f
    xi_minus = robin_exponent(params)

    print(f"x* = {x_star:.4f}, p* = {p_star:.6f}, p*/b = {p_star/params.b:.6f}")

    # ---- Step 2: Build f interpolator ----
    f_interp = build_f_interpolator(grid.x, f_arr, params, X_max, xi_minus)

    # ---- Step 3: Monte Carlo at four initial states ----
    x0_vals = [0.5, 1.0, 4.0, 8.0]
    seeds = [42, 43, 44, 45]

    mc_results = []
    rows = []

    for x0, seed in zip(x0_vals, seeds):
        y0 = params.a * x0 / params.b
        # FD value: interpolate (or use nearest grid node)
        idx = int(round(x0 / grid.dx))
        idx = min(idx, grid.N)
        fd_val = float(f_arr[idx])

        print(f"\n  x0={x0:.1f} (y0={y0:.3f}), FD value={fd_val:.6f}")
        print(f"  Simulating M={n_paths} paths ...", end=" ", flush=True)

        mc_res = mc_value_estimate(
            x0=x0,
            params=params,
            x_star=x_star,
            p_star=p_star,
            f_interp=f_interp,
            fd_value=fd_val,
            n_paths=n_paths,
            dt=dt,
            T_max=T_max,
            seed=seed,
        )
        print(f"MC={mc_res.mc_value:.6f}, SE={mc_res.mc_se:.2e}, "
              f"|FD-MC|={mc_res.abs_diff:.4e}, censored={mc_res.censored_fraction:.4f}")

        mc_results.append(mc_res)
        rows.append({
            "x0": x0,
            "y0": y0,
            "fd_value": fd_val,
            "mc_value": mc_res.mc_value,
            "mc_se": mc_res.mc_se,
            "mc_ci_lo": mc_res.mc_ci_lo,
            "mc_ci_hi": mc_res.mc_ci_hi,
            "abs_diff": mc_res.abs_diff,
            "censored_frac": mc_res.censored_fraction,
            "n_paths": n_paths,
            "dt": dt,
            "seed": seed,
        })

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "mc_validation_table.csv", index=False)

    print("\n=== MC Validation Table ===")
    print(df[["x0", "y0", "fd_value", "mc_value", "mc_se",
              "mc_ci_lo", "mc_ci_hi", "abs_diff"]].to_string(index=False))

    print("\n--- Paper targets (Table 5) ---")
    print("  Abs differences ≈ 3.13e-4, 3.75e-4, 4.26e-4, 2.81e-4 across x0 {0.5,1,4,8}")
    print("  FD values should lie within MC confidence intervals")

    # Check FD within CI
    for i, row in df.iterrows():
        in_ci = row["mc_ci_lo"] <= row["fd_value"] <= row["mc_ci_hi"]
        print(f"  x0={row['x0']}: FD in MC CI = {in_ci}")

    # Save arrays
    np.savez(RESULTS_DIR / "mc_results.npz",
             x0_vals=np.array(x0_vals),
             fd_values=df["fd_value"].values,
             mc_values=df["mc_value"].values,
             mc_ses=df["mc_se"].values)

    # Plot
    plot_mc_validation(mc_results, RESULTS_DIR / "mc_validation.png")

    metrics = {
        "validation_table": df.to_dict(orient="records"),
        "x_star": float(x_star),
        "p_star": float(p_star),
        "mc_settings": {"n_paths": n_paths, "dt": dt, "T_max": T_max},
        "simulation_method": "log-Euler for X_t = X_t*exp((mu_f/X_t - 0.5*sig^2)*dt + sig*sqrt(dt)*Z)",
        "beyond_X_max": "power-law continuation f(x) ~ f(X_max)*(x/X_max)^xi_minus",
        "crossing_convention": "first discrete time n*dt such that X_n <= x*",
    }
    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    print(f"\nAll outputs saved to {RESULTS_DIR}/")
    return df


if __name__ == "__main__":
    df = run_exp6(n_paths=50_000, dt=0.01)
