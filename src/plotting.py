"""
Visualization utilities for the storage-option equilibrium experiments.

All plots use matplotlib with seaborn styling.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import seaborn as sns

from src.fixed_point import EquilibriumResult
from src.primitives import normalized_state

# Apply consistent style
sns.set_theme(style="whitegrid", palette="tab10")
FIGSIZE = (8, 5)


def _save(fig: plt.Figure, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_equilibrium_baseline(result: EquilibriumResult, save_path: str | Path) -> None:
    """Plot baseline f(x), P(x), and storage premium against normalized y."""
    params = result.params
    grid = result.grid
    y = normalized_state(grid.x, params)
    f = result.f / params.b
    P = result.P / params.b
    premium = result.normalized_premium

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    ax.plot(y, f, label=r"$f(x)/b$ (equilibrium)", lw=2)
    ax.plot(y, P, label=r"$P(x)/b$ (fundamental)", lw=1.5, linestyle="--", color="gray")
    ax.axvline(result.y_star, color="red", linestyle=":", lw=1.2, label=rf"$y^*={result.y_star:.4f}$")
    ax.set_xlabel(r"Normalized state $y = ax/b$")
    ax.set_ylabel("Normalized price")
    ax.set_title("Equilibrium Price Function (Baseline)")
    ax.legend()
    ax.set_xlim([0, min(4, y[-1])])

    ax = axes[1]
    ax.plot(y, premium, label=r"$(f-P)/b$ (storage premium)", lw=2, color="tab:orange")
    ax.axvline(result.y_star, color="red", linestyle=":", lw=1.2, label=rf"$y^*={result.y_star:.4f}$")
    ax.set_xlabel(r"Normalized state $y = ax/b$")
    ax.set_ylabel("Normalized premium")
    ax.set_title("Storage Premium (Baseline)")
    ax.legend()
    ax.set_xlim([0, min(4, y[-1])])

    _save(fig, save_path)


def plot_outer_iterates(result: EquilibriumResult, save_path: str | Path) -> None:
    """Plot selected outer iterates of the fixed-point iteration."""
    params = result.params
    grid = result.grid
    y = normalized_state(grid.x, params)

    fig, ax = plt.subplots(figsize=FIGSIZE)

    colors = plt.cm.viridis(np.linspace(0, 0.85, len(result.iterates)))
    for c, (label, h) in zip(colors, result.iterates.items()):
        ax.plot(y, h / params.b, label=f"k={label}", lw=1.5, color=c)

    P_norm = result.P / params.b
    ax.plot(y, P_norm, "k--", lw=1, label="P/b (fundamental)")
    ax.set_xlabel(r"$y = ax/b$")
    ax.set_ylabel("Normalized price h/b")
    ax.set_title("Fixed-Point Iterates")
    ax.legend(fontsize=8, ncol=2)
    ax.set_xlim([0, min(4, y[-1])])
    _save(fig, save_path)


def plot_residuals(residuals: list[float], save_path: str | Path) -> None:
    """Plot outer fixed-point residual history on log scale."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    k = np.arange(1, len(residuals) + 1)

    ax = axes[0]
    ax.semilogy(k, residuals, "o-", lw=2, markersize=4)
    ax.set_xlabel("Outer iteration k")
    ax.set_ylabel(r"$R_k = \|h^{k+1}-h^k\|_\infty$")
    ax.set_title("Outer Residual History")

    ax = axes[1]
    if len(residuals) > 1:
        ratios = [residuals[i] / residuals[i - 1] for i in range(1, len(residuals))]
        ax.plot(k[1:], ratios, "s-", lw=2, markersize=4, color="tab:orange")
        ax.axhline(1.0, color="gray", linestyle="--", lw=1)
        ax.set_xlabel("Outer iteration k")
        ax.set_ylabel(r"$R_k / R_{k-1}$")
        ax.set_title("Residual Ratios")

    _save(fig, save_path)


def plot_grid_convergence(
    delta_x_vals: list[float],
    errors: list[float],
    save_path: str | Path,
) -> None:
    """Log-log plot of L-infinity error vs grid spacing with first-order reference."""
    fig, ax = plt.subplots(figsize=FIGSIZE)
    dx = np.array(delta_x_vals)
    err = np.array(errors)

    ax.loglog(dx, err, "o-", lw=2, markersize=8, label="L∞ error")

    # First-order reference
    ref_scale = err[0] / dx[0]
    ax.loglog(dx, ref_scale * dx, "k--", lw=1.5, label="O(Δx) reference")

    ax.set_xlabel(r"Grid spacing $\Delta x$")
    ax.set_ylabel(r"$\|f_G - f_{ref}\|_\infty$")
    ax.set_title("Grid Convergence: L∞ Error vs Δx")
    ax.legend()
    _save(fig, save_path)


def plot_boundary_comparison(
    y_common: np.ndarray,
    f_large: np.ndarray,
    f_small_robin: np.ndarray,
    f_small_dirichlet: np.ndarray,
    b: float,
    save_path: str | Path,
) -> None:
    """Compare three equilibrium curves (large Robin, small Robin, small Dirichlet)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.plot(y_common, f_large / b, label="Large-domain Robin (ref)", lw=2)
    ax.plot(y_common, f_small_robin / b, "--", label="Small-domain Robin", lw=1.8)
    ax.plot(y_common, f_small_dirichlet / b, ":", label="Small-domain Dirichlet=0", lw=1.8, color="red")
    ax.set_xlabel(r"$y = ax/b$")
    ax.set_ylabel("Normalized price f/b")
    ax.set_title("Boundary Condition Sensitivity")
    ax.legend()

    ax = axes[1]
    ax.semilogy(y_common, np.abs(f_small_robin / b - f_large / b) + 1e-16,
                label="|small Robin − large Robin|", lw=1.8)
    ax.semilogy(y_common, np.abs(f_small_dirichlet / b - f_large / b) + 1e-16,
                "r--", label="|small Dirichlet − large Robin|", lw=1.8)
    ax.set_xlabel(r"$y = ax/b$")
    ax.set_ylabel("Absolute normalized error")
    ax.set_title("Boundary Error Comparison")
    ax.legend()

    _save(fig, save_path)


def plot_comparative_statics(
    y: np.ndarray,
    curves: dict[str, np.ndarray],
    xlabel: str,
    ylabel: str,
    title: str,
    save_path: str | Path,
) -> None:
    """Plot multiple equilibrium curves for comparative statics."""
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for label, curve in curves.items():
        ax.plot(y, curve, label=label, lw=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=9)
    ax.set_xlim([0, min(4, float(y[-1]))])
    _save(fig, save_path)


def plot_volatility_extended(
    sigmas: list[float],
    premiums_y1: list[float],
    thresholds_y: list[float],
    save_path: str | Path,
) -> None:
    """Plot premium at y=1 and threshold y* versus sigma."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    ax.plot(sigmas, premiums_y1, "o-", lw=2, markersize=6)
    ax.set_xlabel(r"Volatility $\sigma$")
    ax.set_ylabel(r"Normalized premium $(f-P)/b$ at $y=1$")
    ax.set_title(r"Storage Premium at $y=1$ vs $\sigma$")

    ax = axes[1]
    ax.plot(sigmas, thresholds_y, "s-", lw=2, markersize=6, color="tab:orange")
    ax.set_xlabel(r"Volatility $\sigma$")
    ax.set_ylabel(r"Normalized threshold $y^*$")
    ax.set_title(r"Selling Threshold $y^*$ vs $\sigma$")

    _save(fig, save_path)


def plot_rdelta_heatmap(
    r_vals: np.ndarray,
    delta_vals: np.ndarray,
    threshold_surface: np.ndarray,
    save_path: str | Path,
) -> None:
    """Heatmap of normalized threshold y* over (r, delta) grid."""
    import pandas as pd
    df = pd.DataFrame(
        threshold_surface,
        index=[f"{r:.3f}" for r in r_vals],
        columns=[f"{d:.3f}" for d in delta_vals],
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(df, ax=ax, cmap="YlOrRd", annot=True, fmt=".3f",
                cbar_kws={"label": r"$y^*$"})
    ax.set_xlabel(r"$\delta$ (depreciation)")
    ax.set_ylabel(r"$r$ (discount rate)")
    ax.set_title(r"Normalized Threshold $y^*$ over $(r, \delta)$ Grid")
    _save(fig, save_path)


def plot_normalization_collapse(
    y_common: np.ndarray,
    curves_f: dict[str, np.ndarray],
    curves_premium: dict[str, np.ndarray],
    save_path: str | Path,
) -> None:
    """Show normalized collapse of f/b and (f-P)/b curves across (a,b) pairs."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    for label, curve in curves_f.items():
        ax.plot(y_common, curve, label=label, lw=2)
    ax.set_xlabel(r"$y = ax/b$")
    ax.set_ylabel("Normalized price f/b")
    ax.set_title(r"Normalization Collapse: $f/b$ vs $y$")
    ax.legend(fontsize=8)

    ax = axes[1]
    for label, curve in curves_premium.items():
        ax.plot(y_common, curve, label=label, lw=2)
    ax.set_xlabel(r"$y = ax/b$")
    ax.set_ylabel("Normalized premium (f-P)/b")
    ax.set_title(r"Normalization Collapse: Premium vs $y$")
    ax.legend(fontsize=8)

    _save(fig, save_path)


def plot_mc_validation(mc_results: list, save_path: str | Path) -> None:
    """Plot Monte Carlo validation: FD values vs MC estimates with error bars."""
    x0s = [r.x0 for r in mc_results]
    fd_vals = [r.fd_value for r in mc_results]
    mc_vals = [r.mc_value for r in mc_results]
    mc_ses = [r.mc_se for r in mc_results]

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.errorbar(range(len(mc_results)), mc_vals, yerr=[1.96 * se for se in mc_ses],
                fmt="o", capsize=5, label="MC ± 1.96 SE", lw=2, markersize=6)
    ax.plot(range(len(mc_results)), fd_vals, "D", color="red", markersize=8,
            label="Finite-difference value", zorder=5)
    ax.set_xticks(range(len(mc_results)))
    ax.set_xticklabels([f"x₀={x:.1f}" for x in x0s])
    ax.set_ylabel("Equilibrium Value")
    ax.set_title("Monte Carlo Validation vs Finite-Difference")
    ax.legend()
    _save(fig, save_path)


def plot_survival_curves(
    sigma_vals: list[float],
    tau_samples_list: list[np.ndarray],
    save_path: str | Path,
    T_grid_max: float = 30.0,
) -> None:
    """Plot empirical survival curves of selling times for different sigma."""
    fig, ax = plt.subplots(figsize=FIGSIZE)
    t_grid = np.linspace(0, T_grid_max, 500)

    for sigma, tau_samples in zip(sigma_vals, tau_samples_list):
        # Empirical survival: S(t) = fraction of paths with tau* > t
        surv = np.array([np.mean(tau_samples > t) for t in t_grid])
        ax.plot(t_grid, surv, label=rf"$\sigma={sigma}$", lw=2)

    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"$S(t) = P(\tau^* > t)$")
    ax.set_title("Empirical Survival Curves of Optimal Selling Time")
    ax.legend()
    _save(fig, save_path)


def plot_selling_time_distribution(
    survival_data: dict,
    summary_df,
    save_path: str | Path,
) -> None:
    """
    Plot survival curves and summary statistics for selling-time distributions.

    Parameters
    ----------
    survival_data : dict keyed by sigma with {'t', 'S', 'mean', 'median'}
    summary_df : pd.DataFrame with selling-time summary statistics
    save_path : output file path
    """
    import pandas as pd
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ---- Survival curves ----
    ax = axes[0]
    colors = plt.cm.tab10(np.linspace(0, 0.6, len(survival_data)))
    for c, (sigma, d) in zip(colors, survival_data.items()):
        ax.plot(d["t"], d["S"], lw=2, color=c, label=rf"$\sigma={sigma}$")
        ax.axvline(d["mean"], lw=1.2, ls="--", color=c, alpha=0.6)
        ax.axvline(d["median"], lw=1.2, ls=":", color=c, alpha=0.6)
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"$S(t) = P(\tau^* > t)$")
    ax.set_title(r"Empirical Survival Curves of $\tau^*$ (dashed=mean, dotted=median)")
    ax.legend()

    # ---- Quantile summary ----
    ax = axes[1]
    sigmas = summary_df["sigma"].values
    for q_col, marker, label in [
        ("q25_tau", "^", "Q25"),
        ("median_tau", "o", "Median"),
        ("mean_tau", "s", "Mean"),
        ("q75_tau", "v", "Q75"),
        ("q90_tau", "D", "Q90"),
    ]:
        ax.plot(sigmas, summary_df[q_col].values, f"{marker}-", lw=2,
                markersize=6, label=label)
    ax.set_xlabel(r"Volatility $\sigma$")
    ax.set_ylabel(r"$\tau^*$ quantile")
    ax.set_title(r"Selling-Time Quantiles vs $\sigma$")
    ax.legend(fontsize=8)

    _save(fig, save_path)
