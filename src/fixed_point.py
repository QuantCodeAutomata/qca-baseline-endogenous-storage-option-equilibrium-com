"""
Outer fixed-point iteration for the endogenous storage-option equilibrium.

Iterates T: h -> V (obstacle solve with drift based on h) until convergence.

Custom implementation — Context7 found no library equivalent (paper §2–3).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from src.grid import Grid
from src.obstacle import solve_obstacle_fast, ObstacleSolution
from src.primitives import (
    ModelParams,
    fundamental_price,
    equilibrium_drift,
)


@dataclass
class EquilibriumResult:
    """Full result of the outer fixed-point equilibrium solver."""
    f: np.ndarray                  # Converged equilibrium price function
    P: np.ndarray                  # Fundamental price on grid
    active_set: np.ndarray         # Stopping region indicator
    residuals: list[float]         # Outer residuals R_k = ||h^{k+1} - h^k||_inf
    outer_iters: int               # Total outer iterations
    iterates: dict[int, np.ndarray] # Selected intermediate iterates
    policy_iters_history: list[int] # Policy iterations per outer step
    converged: bool
    tol_outer: float
    grid: Grid
    params: ModelParams

    @property
    def x_star(self) -> float:
        """Estimated selling threshold x* (last stopping node)."""
        stopping_nodes = np.where(self.active_set[1:-1])[0] + 1  # interior
        if len(stopping_nodes) == 0:
            return 0.0
        return self.grid.x[stopping_nodes[-1]]

    @property
    def y_star(self) -> float:
        """Normalized threshold y* = a*x*/b."""
        return self.params.a * self.x_star / self.params.b

    @property
    def p_star(self) -> float:
        """Threshold price p* = P(x*)."""
        return fundamental_price(np.array([self.x_star]), self.params)[0]

    @property
    def premium(self) -> np.ndarray:
        """Storage premium f - P."""
        return self.f - self.P

    @property
    def normalized_premium(self) -> np.ndarray:
        """Normalized premium (f - P) / b."""
        return self.premium / self.params.b

    @property
    def normalized_f(self) -> np.ndarray:
        """Normalized equilibrium price f/b."""
        return self.f / self.params.b


def solve_equilibrium(
    params: ModelParams,
    grid: Grid,
    tol_outer: float = 1e-10,
    max_outer_iters: int = 200,
    bc_type: str = "robin",
    tol_policy: float = 1e-12,
    save_iterates: Optional[list[int]] = None,
) -> EquilibriumResult:
    """
    Solve the endogenous storage-option equilibrium by outer fixed-point iteration.

    Algorithm:
        1. Initialize h^(0) = P (fundamental price).
        2. For k = 0, 1, 2, ...:
           a. Compute drift mu_i from h^(k) at each grid node.
           b. Solve obstacle problem min{V-P, rV-A_{h^(k)}V}=0 → V = T h^(k).
           c. Set h^(k+1) = V.
           d. Compute R_k = ||h^(k+1) - h^(k)||_inf.
           e. Stop if R_k < tol_outer.

    Parameters
    ----------
    params : ModelParams
    grid : Grid
    tol_outer : outer convergence tolerance (default 1e-10)
    max_outer_iters : safety cap on outer iterations
    bc_type : 'robin' (default) or 'dirichlet_zero'
    tol_policy : inner policy-iteration tolerance
    save_iterates : list of outer iteration indices to save (default: standard set)

    Returns
    -------
    EquilibriumResult
    """
    if save_iterates is None:
        save_iterates = [0, 1, 2, 4, 8]

    P = fundamental_price(grid.x, params)

    # Initialize h^(0) = P
    h = P.copy()
    h[0] = params.b   # ensure left BC

    iterates: dict[int, np.ndarray] = {}
    if 0 in save_iterates:
        iterates[0] = h.copy()

    residuals: list[float] = []
    policy_iters_history: list[int] = []
    last_obstacle: Optional[ObstacleSolution] = None
    converged = False

    for k in range(max_outer_iters):
        # Compute drift from current candidate h^(k)
        mu = equilibrium_drift(grid.x, h, params)

        # Initial guess: use previous solution if available
        V_init = last_obstacle.V if last_obstacle is not None else h.copy()

        # Solve obstacle problem T h^(k)
        sol = solve_obstacle_fast(
            grid, params, mu, P,
            V_init=V_init,
            bc_type=bc_type,
            tol_policy=tol_policy,
        )
        last_obstacle = sol

        h_new = sol.V
        policy_iters_history.append(sol.policy_iters)

        # Outer residual
        R_k = np.max(np.abs(h_new - h))
        residuals.append(R_k)

        h = h_new

        if (k + 1) in save_iterates:
            iterates[k + 1] = h.copy()

        if R_k < tol_outer:
            converged = True
            outer_iters = k + 1
            break
    else:
        outer_iters = max_outer_iters

    # Save final iterate
    iterates["final"] = h.copy()

    return EquilibriumResult(
        f=h,
        P=P,
        active_set=last_obstacle.active_set if last_obstacle else np.zeros(grid.N + 1, dtype=bool),
        residuals=residuals,
        outer_iters=outer_iters,
        iterates=iterates,
        policy_iters_history=policy_iters_history,
        converged=converged,
        tol_outer=tol_outer,
        grid=grid,
        params=params,
    )
