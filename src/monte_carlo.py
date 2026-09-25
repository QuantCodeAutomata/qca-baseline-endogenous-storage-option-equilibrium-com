"""
Monte Carlo simulation of the equilibrium-controlled diffusion for validation
and optimal-selling-time distribution analysis.

Uses log-Euler discretization for positivity-preserving path simulation and
first-passage time estimation below/at the equilibrium threshold x*.

Custom implementation — Context7 found no library equivalent (paper §4).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import interpolate

from src.primitives import ModelParams, generalized_inverse, robin_exponent


@dataclass
class MCResult:
    """Result of a Monte Carlo simulation run."""
    x0: float
    y0: float
    fd_value: float
    mc_value: float
    mc_se: float
    mc_ci_lo: float
    mc_ci_hi: float
    abs_diff: float
    n_paths: int
    dt: float
    tau_samples: Optional[np.ndarray] = None
    censored_fraction: float = 0.0


def build_f_interpolator(
    x_grid: np.ndarray,
    f_grid: np.ndarray,
    params: ModelParams,
    X_max: float,
    xi_minus: float,
) -> callable:
    """
    Build a monotone piecewise-linear interpolator for f(x) on [0, X_max],
    with asymptotic power-law continuation beyond X_max:
        f(x) ≈ f(X_max) * (x / X_max)^{xi_-}  for x > X_max.

    Parameters
    ----------
    x_grid : grid nodes
    f_grid : equilibrium f values on grid
    params : ModelParams
    X_max : right boundary of grid
    xi_minus : characteristic exponent (< 0, so f decays)

    Returns
    -------
    f_interp : callable, takes scalar or array x, returns f(x)
    """
    # scipy PchipInterpolator is monotone-preserving; use it for interpolation
    # within domain. But per implementation notes, use piecewise linear.
    f_lin = interpolate.interp1d(
        x_grid, f_grid, kind="linear", bounds_error=False,
        fill_value=(f_grid[0], f_grid[-1])
    )
    f_X_max = f_grid[-1]

    def f_interp(x: np.ndarray) -> np.ndarray:
        x = np.atleast_1d(np.asarray(x, dtype=float))
        result = np.where(
            x <= X_max,
            f_lin(x),
            f_X_max * (x / X_max) ** xi_minus,
        )
        # Clip to [0, params.b] as f is bounded
        return np.clip(result, 0.0, params.b)

    return f_interp


def simulate_equilibrium_paths(
    x0: float,
    params: ModelParams,
    x_star: float,
    p_star: float,
    f_interp: callable,
    n_paths: int,
    dt: float,
    T_max: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """
    Simulate M paths of dX_t = mu_f(X_t)dt + sigma*X_t*dB_t using log-Euler.

    Log-Euler update:
        X_{n+1} = X_n * exp(((mu_f(X_n)/X_n) - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z_n)

    Stop each path when X_t <= x* (first-passage below threshold).

    Parameters
    ----------
    x0 : initial state
    params : ModelParams
    x_star : selling threshold
    p_star : threshold payoff P(x*) = f(x*)
    f_interp : callable interpolating f
    n_paths : M
    dt : time step
    T_max : maximum simulation horizon
    rng : numpy random generator

    Returns
    -------
    tau_samples : array of first-passage times (length M)
    censored_frac : fraction of paths not crossing by T_max
    """
    n_steps = int(T_max / dt)
    sig = params.sigma
    r = params.r

    tau = np.full(n_paths, T_max)     # default: censored at T_max
    active = np.ones(n_paths, dtype=bool)  # still running
    X = np.full(n_paths, x0)

    for step in range(n_steps):
        if not np.any(active):
            break

        # Compute drift for active paths
        X_active = X[active]
        f_vals = f_interp(X_active)
        Q_vals = generalized_inverse(f_vals, params)
        mu_active = (params.m - params.delta) * X_active - (1.0 - params.delta) * Q_vals

        # Log-Euler step
        Z = rng.standard_normal(np.sum(active))
        log_drift = mu_active / X_active - 0.5 * sig ** 2
        X[active] = X_active * np.exp(log_drift * dt + sig * np.sqrt(dt) * Z)

        # Clip to non-negative
        X[active] = np.maximum(X[active], 0.0)

        # Check first passage: X <= x*
        crossed = active & (X <= x_star)
        tau[crossed] = (step + 1) * dt
        active[crossed] = False

    censored_frac = np.sum(active) / n_paths
    return tau, censored_frac


def mc_value_estimate(
    x0: float,
    params: ModelParams,
    x_star: float,
    p_star: float,
    f_interp: callable,
    fd_value: float,
    n_paths: int = 100_000,
    dt: float = 0.005,
    T_max: float = 50.0,
    seed: int = 42,
) -> MCResult:
    """
    Estimate equilibrium value at x0 via Monte Carlo first-passage.

    Estimator: f_hat_MC(x0) = (1/M) * sum_j [ e^{-r*tau_j*} * p* ]

    Parameters
    ----------
    x0 : initial state
    params : ModelParams
    x_star : selling threshold (from PDE solve)
    p_star : threshold price P(x*)
    f_interp : callable for f(x)
    fd_value : finite-difference equilibrium value at x0
    n_paths : number of simulation paths (M)
    dt : time step
    T_max : maximum horizon
    seed : random seed

    Returns
    -------
    MCResult
    """
    from src.primitives import normalized_state
    rng = np.random.default_rng(seed)

    # Special case: x0 <= x* → immediate stopping
    if x0 <= x_star:
        mc_val = p_star
        return MCResult(
            x0=x0, y0=params.a * x0 / params.b,
            fd_value=fd_value, mc_value=mc_val, mc_se=0.0,
            mc_ci_lo=mc_val, mc_ci_hi=mc_val,
            abs_diff=abs(mc_val - fd_value),
            n_paths=0, dt=dt,
        )

    tau_samples, censored_frac = simulate_equilibrium_paths(
        x0=x0, params=params, x_star=x_star, p_star=p_star,
        f_interp=f_interp, n_paths=n_paths, dt=dt, T_max=T_max, rng=rng,
    )

    # Discounted payoffs
    payoffs = np.exp(-params.r * tau_samples) * p_star

    mc_val = float(np.mean(payoffs))
    mc_se = float(np.std(payoffs) / np.sqrt(n_paths))
    mc_ci_lo = mc_val - 1.96 * mc_se
    mc_ci_hi = mc_val + 1.96 * mc_se

    y0 = params.a * x0 / params.b

    return MCResult(
        x0=x0,
        y0=y0,
        fd_value=fd_value,
        mc_value=mc_val,
        mc_se=mc_se,
        mc_ci_lo=mc_ci_lo,
        mc_ci_hi=mc_ci_hi,
        abs_diff=abs(mc_val - fd_value),
        n_paths=n_paths,
        dt=dt,
        tau_samples=tau_samples,
        censored_fraction=censored_frac,
    )


def simulate_selling_time_distribution(
    x0: float,
    params: ModelParams,
    x_star: float,
    f_interp: callable,
    n_paths: int = 100_000,
    dt: float = 0.005,
    T_max: float = 60.0,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """
    Simulate the distribution of optimal selling times tau* from x0.

    Parameters
    ----------
    x0 : initial state
    params : ModelParams
    x_star : equilibrium selling threshold
    f_interp : callable for f(x)
    n_paths : M
    dt : time step
    T_max : maximum horizon
    seed : random seed

    Returns
    -------
    tau_samples : array length M
    censored_frac : fraction censored at T_max
    """
    from src.primitives import fundamental_price
    p_star = float(fundamental_price(np.array([x_star]), params)[0])
    rng = np.random.default_rng(seed)
    tau_samples, censored_frac = simulate_equilibrium_paths(
        x0=x0, params=params, x_star=x_star, p_star=p_star,
        f_interp=f_interp, n_paths=n_paths, dt=dt, T_max=T_max, rng=rng,
    )
    return tau_samples, censored_frac


def simulate_selling_times(
    x0: float,
    params: ModelParams,
    x_star: float,
    f_interp: callable,
    n_paths: int = 100_000,
    dt: float = 0.005,
    T_max: float = 60.0,
    seed: int = 42,
) -> tuple[np.ndarray, int]:
    """
    Simulate optimal selling times tau* and return samples with integer censored count.

    Convenience wrapper around simulate_selling_time_distribution for exp_7.

    Parameters
    ----------
    x0 : initial state
    params : ModelParams
    x_star : equilibrium selling threshold
    f_interp : callable for f(x)
    n_paths : M
    dt : time step
    T_max : maximum horizon
    seed : random seed

    Returns
    -------
    tau_samples : array of length M
    n_censored : integer count of censored paths
    """
    tau_samples, censored_frac = simulate_selling_time_distribution(
        x0=x0, params=params, x_star=x_star,
        f_interp=f_interp, n_paths=n_paths, dt=dt,
        T_max=T_max, seed=seed,
    )
    n_censored = int(round(censored_frac * n_paths))
    return tau_samples, n_censored
