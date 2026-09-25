"""
Policy-iteration solver for the stationary obstacle problem:
    min{ V - P, r*V - A_h V } = 0 on x > 0

with left Dirichlet V(0) = b and right Robin/Dirichlet far-field BC.

Custom implementation — Context7 found no library equivalent (paper §3.2–3.3).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import scipy.sparse.linalg as spla

from src.grid import Grid
from src.operator import build_fd_system_vectorized
from src.primitives import ModelParams


@dataclass
class ObstacleSolution:
    """Result of one obstacle-problem solve."""
    V: np.ndarray              # Full solution array length N+1
    active_set: np.ndarray     # Boolean mask length N+1: True = stopping node
    policy_iters: int          # Number of policy iterations used
    tol_complementarity: float = 1e-10


def solve_obstacle(
    grid: Grid,
    params: ModelParams,
    mu: np.ndarray,
    P: np.ndarray,
    V_init: Optional[np.ndarray] = None,
    bc_type: str = "robin",
    tol_policy: float = 1e-12,
    max_policy_iters: int = 500,
) -> ObstacleSolution:
    """
    Solve the discrete obstacle problem by policy iteration.

        min{ V_i - P_i, r*V_i - (A_h^Dx V)_i } = 0  for i = 1,...,N-1
        V_0 = b  (left BC)
        Robin or Dirichlet BC at i = N

    At each policy step:
      - Stopping nodes: V_i = P_i
      - Continuation nodes: solve (r*I - A_h^Dx) V = 0

    Iterate until active set no longer changes.

    Parameters
    ----------
    grid : Grid
    params : ModelParams
    mu : drift array length N+1 (already computed from current candidate h)
    P : obstacle (fundamental price) array length N+1
    V_init : initial guess for V, length N+1 (default: start from P)
    bc_type : 'robin' or 'dirichlet_zero'
    tol_policy : complementarity tolerance for active-set classification
    max_policy_iters : maximum policy iterations

    Returns
    -------
    ObstacleSolution
    """
    N = grid.N

    # Build the full sparse system (continuation nodes only; we'll embed BCs)
    L_full, rhs_bc_full = build_fd_system_vectorized(grid, params, mu, bc_type)

    # Initialize solution
    if V_init is None:
        V = P.copy()
    else:
        V = V_init.copy()
    V[0] = params.b  # enforce left BC always

    # Always start with EMPTY active set to avoid trivial all-stopping fixed point.
    active = np.zeros(N - 1, dtype=bool)   # interior only (length N-1)
    # Node N (right BC) is never in active set for obstacle problem
    # (Robin BC determines V_N)

    for policy_iter in range(max_policy_iters):
        # Build reduced system:
        # unknowns: V[1:N+1] (length N)
        # rows in L_full correspond to these unknowns

        # Right-hand side from left BC
        rhs = rhs_bc_full.copy()

        # Embed stopping-set constraints: for active interior nodes i (1..N-1)
        # row k = i-1 in L: replace with identity row, rhs = P_i
        # We modify a copy of L for this solve

        # Work with dense-ish approach: build system then zero out stopping rows
        # and replace with identity. For large N use sparse modifications.
        L_mod = L_full.tolil()

        for idx in range(N - 1):
            if active[idx]:
                i = idx + 1   # physical node index
                # Zero out row idx, set diagonal to 1, rhs to P_i
                L_mod[idx, :] = 0.0
                L_mod[idx, idx] = 1.0
                rhs[idx] = P[i]

        L_mod = L_mod.tocsr()
        # Solve the linear system
        V_inner = spla.spsolve(L_mod, rhs)  # V[1:N+1]

        # Reconstruct full solution
        V_new = np.empty(N + 1)
        V_new[0] = params.b
        V_new[1:] = V_inner

        # Clip to obstacle from below on interior nodes (numerical safeguard)
        V_new[1:N] = np.maximum(V_new[1:N], P[1:N])

        # Reclassify: stopping iff V_new == P (two-way, no node ever locked)
        new_active = V_new[1:N] <= P[1:N] + tol_policy

        # Check convergence of active set
        if np.array_equal(new_active, active):
            V = V_new
            active = new_active
            break

        active = new_active
        V = V_new
    else:
        V = V_new
        active = new_active

    # Final active mask over full grid (length N+1)
    full_active = np.zeros(N + 1, dtype=bool)
    full_active[0] = True  # left boundary is always "at obstacle" since V(0)=b=P if P(0)=b
    full_active[1:N] = active
    # Node N: not active (Robin BC)

    return ObstacleSolution(
        V=V,
        active_set=full_active,
        policy_iters=policy_iter + 1,
        tol_complementarity=tol_policy,
    )


def solve_obstacle_fast(
    grid: Grid,
    params: ModelParams,
    mu: np.ndarray,
    P: np.ndarray,
    V_init: Optional[np.ndarray] = None,
    bc_type: str = "robin",
    tol_policy: float = 1e-12,
    max_policy_iters: int = 500,
) -> ObstacleSolution:
    """
    Policy-iteration solver for the obstacle problem using an all-stopping
    initialization and two-way active-set reclassification.

    Starting from all-stopping (V = P) avoids the degenerate all-continuation
    starting point where the unconstrained PDE gives V < P near the left
    boundary, falsely enlarging the stopping region.

    Two-way reclassification:
      - Stopping → continuation: PDE residual r*V_i - (A_h V)_i < -tol at
        a stopping node means waiting strictly dominates stopping immediately.
      - Continuation → stopping: V_i < P_i + tol at a continuation node means
        the obstacle constraint is violated; clamp to obstacle.

    Parameters
    ----------
    Same as solve_obstacle.

    Returns
    -------
    ObstacleSolution
    """
    N = grid.N
    # Build the full PDE matrix (no active-set modification yet)
    L_full, rhs_bc_full = build_fd_system_vectorized(grid, params, mu, bc_type)
    L_full_csr = L_full.tocsr()

    # Initialize: start from all-stopping (V = P) so that the first residual
    # check immediately identifies which nodes belong in continuation.
    # If V_init is provided, use it as the solution guess but still start
    # with the all-stopping active set to get correct residuals.
    if V_init is not None:
        V = V_init.copy()
        V[0] = params.b
        V[1:N] = np.maximum(V[1:N], P[1:N])
        # Derive initial active set from the guess: stopping where V ≈ P
        active = V[1:N] <= P[1:N] + tol_policy
    else:
        V = P.copy()
        V[0] = params.b
        active = np.ones(N - 1, dtype=bool)  # all stopping initially

    policy_iter = 0
    for policy_iter in range(max_policy_iters):
        # ---- Build modified linear system ----
        rhs = rhs_bc_full.copy()
        L_mod = L_full.tolil()
        active_k = np.where(active)[0]
        for k in active_k:
            L_mod[k, :] = 0.0
            L_mod[k, k] = 1.0
            rhs[k] = P[k + 1]

        # Solve for V[1:N+1]
        V_inner = spla.spsolve(L_mod.tocsr(), rhs)
        V_new = np.empty(N + 1)
        V_new[0] = params.b
        V_new[1:] = V_inner
        # Safety clip: continuation nodes must respect obstacle from below
        V_new[1:N] = np.maximum(V_new[1:N], P[1:N])

        # ---- Two-way reclassification ----
        # PDE residual at ALL interior nodes using current V_new:
        #   pde_res[k] = (L_full @ V_new[1:])[k] - rhs_bc_full[k]
        #              ≈ r*V_new[k+1] - (A_h^Dx V_new)[k+1]
        pde_res = L_full_csr @ V_new[1:] - rhs_bc_full  # length N

        # Two-way reclassification (vectorized):
        # Stopping → continuation if PDE residual < -tol (continuing is strictly better)
        # Continuation → stopping if V violates obstacle within tol
        pde_int = pde_res[:N - 1]   # PDE residuals at interior nodes only
        stop_to_cont = active & (pde_int < -tol_policy)
        cont_to_stop = (~active) & (V_new[1:N] <= P[1:N] + tol_policy)
        new_active = active.copy()
        new_active[stop_to_cont] = False
        new_active[cont_to_stop] = True

        # Check convergence
        if np.array_equal(new_active, active):
            V = V_new
            active = new_active
            break

        active = new_active
        V = V_new

    full_active = np.zeros(N + 1, dtype=bool)
    full_active[1:N] = active

    return ObstacleSolution(
        V=V,
        active_set=full_active,
        policy_iters=policy_iter + 1,
    )
