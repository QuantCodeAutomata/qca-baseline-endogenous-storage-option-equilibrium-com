"""
Experiment 7: Distribution of optimal selling times under equilibrium policy.

Simulates tau* = inf{t: X_t <= x*} for sigma in {0.10, 0.25, 0.50}, starting
from y0=0.5 (x0=2.0). Reproduces summary statistics and survival curves.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.fixed_point import solve_equilibrium
from src.grid import Grid
from src.monte_carlo import build_f_interpolator, simulate_selling_times
from src.plotting import plot_selling_time_distribution
from src.primitives import ModelParams, robin_exponent, normalized_state

RESULTS_DIR = Path("results/exp_7")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_exp7(
    tol_outer: float = 1e-10,
    n_nodes: int = 1601,
    n_paths: int = 200_000,
    dt: float = 0.002,
    T_max: float = 60.0,
) -> pd.DataFrame:
    """
    Run selling-time distribution experiment for sigma in {0.10, 0.25, 0.50}.

    Parameters
    ----------
    tol_outer : outer fixed-point tolerance
    n_nodes : grid nodes for PDE solve
    n_paths : simulation paths per sigma
    dt : log-Euler time step
    T_max : maximum simulation horizon

    Returns
    -------
    pd.DataFrame with summary statistics across sigma values
    """
    print("=" * 60)
    print("EXP 7: Distribution of Optimal Selling Times")
    print("=" * 60)
    print(f"Settings: M={n_paths}, dt={dt}, T_max={T_max}")

    sigma_vals = [0.10, 0.25, 0.50]
    seeds = [100, 101, 102]

    x0 = 2.0   # y0=0.5 under baseline a=0.05, b=0.20: x0=y0*(b/a)=0.5*4=2.0

    all_tau_samples = {}
    summary_rows = []
    survival_data = {}

    for sigma, seed in zip(sigma_vals, seeds):
        params = ModelParams(a=0.05, b=0.20, r=0.05, delta=0.15, m=0.0, sigma=sigma)
        X_max = 4.0 * params.scale
        N = n_nodes - 1
        grid = Grid(N=N, X_max=X_max)
        xi_minus = robin_exponent(params)

        print(f"\n--- sigma={sigma} ---")
        print(f"  Solving PDE equilibrium ...", end=" ", flush=True)
        result = solve_equilibrium(params, grid, tol_outer=tol_outer,
                                   save_iterates=[], bc_type="robin")
        print(f"done. x*={result.x_star:.4f}, iters={result.outer_iters}")

        f_interp = build_f_interpolator(grid.x, result.f, params, X_max, xi_minus)

        print(f"  Simulating {n_paths} paths from x0={x0} (y0=0.5) ...", end=" ", flush=True)
        tau_samples, n_censored = simulate_selling_times(
            x0=x0,
            params=params,
            x_star=result.x_star,
            f_interp=f_interp,
            n_paths=n_paths,
            dt=dt,
            T_max=T_max,
            seed=seed,
        )
        cens_frac = n_censored / n_paths
        print(f"done. Censored: {n_censored} ({100*cens_frac:.2f}%)")

        mean_tau = float(np.mean(tau_samples))
        q25 = float(np.percentile(tau_samples, 25))
        median = float(np.median(tau_samples))
        q75 = float(np.percentile(tau_samples, 75))
        q90 = float(np.percentile(tau_samples, 90))

        print(f"  Mean={mean_tau:.4f}, Median={median:.4f}, Q25={q25:.4f}, "
              f"Q75={q75:.4f}, Q90={q90:.4f}")

        summary_rows.append({
            "sigma": sigma,
            "x_star": float(result.x_star),
            "y_star": float(result.y_star),
            "mean_tau": mean_tau,
            "q25_tau": q25,
            "median_tau": median,
            "q75_tau": q75,
            "q90_tau": q90,
            "censored_frac": cens_frac,
            "n_paths": n_paths,
        })

        # Survival function
        tau_sorted = np.sort(tau_samples)
        S = 1.0 - np.arange(1, len(tau_sorted) + 1) / len(tau_sorted)
        t_grid = np.linspace(0, min(T_max, float(tau_sorted[-1])), 500)
        S_grid = np.interp(t_grid, tau_sorted, S, left=1.0, right=0.0)
        survival_data[sigma] = {"t": t_grid, "S": S_grid, "mean": mean_tau, "median": median}

        all_tau_samples[sigma] = tau_samples

        np.savez(RESULTS_DIR / f"tau_samples_sigma{sigma:.2f}.npz",
                 tau_samples=tau_samples, t_grid=t_grid, S_grid=S_grid)

    df = pd.DataFrame(summary_rows)
    df.to_csv(RESULTS_DIR / "selling_times_summary.csv", index=False)

    print("\n=== Selling Time Summary ===")
    print(df[["sigma", "mean_tau", "q25_tau", "median_tau", "q75_tau", "q90_tau",
              "censored_frac"]].to_string(index=False))

    print("\n--- Paper targets (Table 6, y0=0.5) ---")
    print("  sigma=0.10: mean≈3.393, median≈3.381")
    print("  sigma=0.25: mean≈3.353, median≈3.270")
    print("  sigma=0.50: mean≈3.246, median≈2.968")

    # Plot survival curves
    plot_selling_time_distribution(survival_data, df,
                                    RESULTS_DIR / "selling_time_survival.png")

    metrics = {
        "summary": df.to_dict(orient="records"),
        "initial_state": {"x0": x0, "y0": 0.5},
        "mc_settings": {"n_paths": n_paths, "dt": dt, "T_max": T_max},
    }
    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    print(f"\nAll outputs saved to {RESULTS_DIR}/")
    return df


if __name__ == "__main__":
    df = run_exp7(n_paths=50_000, dt=0.01)
