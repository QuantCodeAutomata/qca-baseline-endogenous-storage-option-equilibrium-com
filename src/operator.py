"""
Monotone finite-difference operator assembly for the storage-option equilibrium.

Implements the upwind finite-difference generator A_h^Dx and constructs
the sparse linear system (r*I - A_h^Dx) with left Dirichlet and right Robin BCs.

Custom implementation — Context7 found no library equivalent (paper §3.2).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from src.grid import Grid
from src.primitives import ModelParams, robin_exponent


def build_fd_system(
    grid: Grid,
    params: ModelParams,
    mu: np.ndarray,
    bc_type: str = "robin",
) -> sp.csr_matrix:
    """
    Build the sparse N x N linear system L such that L @ V[1:] = rhs,
    where V[0] = b is enforced by the left boundary condition.

    The unknowns are V[1], V[2], ..., V[N], which correspond to
    grid nodes x_1, ..., x_N. The full system (for continuation nodes)
    is (r*I - A_h^Dx) V = 0, with boundary conditions embedded.

    Parameters
    ----------
    grid : Grid with N intervals and X_max
    params : ModelParams
    mu : array of length N+1, equilibrium drift at all grid nodes
    bc_type : 'robin' (default, asymptotic) or 'dirichlet_zero' (V_N = 0)

    Returns
    -------
    L : (N, N) sparse CSR matrix for unknowns [V_1, ..., V_N]
    rhs_bc : (N,) array of right-hand-side contributions from left BC (V_0 = b)
    """
    N = grid.N
    dx = grid.dx
    x = grid.x          # length N+1
    sig2 = params.sigma ** 2

    # Pre-compute diffusion coefficient at each node
    # d_i = 0.5 * sigma^2 * x_i^2 / dx^2
    d = 0.5 * sig2 * x ** 2 / dx ** 2   # length N+1

    # Build tridiagonal entries for interior nodes i = 1, ..., N-1
    # Unknowns: v_k = V_{k+1}, k = 0, ..., N-1  (shift index by -1)
    # We use direct row-by-row assembly into sparse format

    rows = []
    cols = []
    vals = []
    rhs_bc = np.zeros(N)   # contributions from V_0 = b (left BC)

    # ---- Interior rows: i = 1, ..., N-1 (rows 0, ..., N-2 in unknown vector) ----
    for i in range(1, N):
        k = i - 1   # row index in the N x N system
        di = d[i]
        mui = mu[i]

        # Diagonal: r + 2*d_i + |mu_i|/dx
        diag = params.r + 2.0 * di + abs(mui) / dx

        if mui >= 0.0:
            # Upwind-forward: lower coeff = -d_i, upper coeff = -(d_i + mu_i/dx)
            lower = -di
            upper = -(di + mui / dx)
        else:
            # Upwind-backward: lower coeff = -(d_i - mu_i/dx), upper = -d_i
            lower = -(di - mui / dx)
            upper = -di

        # Left neighbour: V_{i-1}
        if i - 1 == 0:
            # V_0 = b is the left BC → move contribution to rhs
            rhs_bc[k] -= lower * params.b
        else:
            rows.append(k)
            cols.append(i - 2)   # column index of V_{i-1} in unknown vector
            vals.append(lower)

        # Diagonal: V_i
        rows.append(k)
        cols.append(k)
        vals.append(diag)

        # Right neighbour: V_{i+1} (always include; for i=N-1 upper nbr is V_N)
        rows.append(k)
        cols.append(i)   # column index of V_{i+1}: ranges 1..N-1
        vals.append(upper)

    # ---- Right boundary row: row N-1 in unknown vector (corresponds to V_N) ----
    k_bc = N - 1
    if bc_type == "robin":
        xi_minus = robin_exponent(params)
        # -V_{N-1} + (1 - xi_- * dx / X_max) * V_N = 0
        coeff_Nm1 = -1.0
        coeff_N = 1.0 - xi_minus * dx / grid.X_max
        # V_{N-1} is unknown at column N-2
        rows.append(k_bc)
        cols.append(N - 2)
        vals.append(coeff_Nm1)
        # V_N is unknown at column N-1
        rows.append(k_bc)
        cols.append(N - 1)
        vals.append(coeff_N)
    elif bc_type == "dirichlet_zero":
        # V_N = 0 → row: 1 * V_N = 0
        rows.append(k_bc)
        cols.append(N - 1)
        vals.append(1.0)
    else:
        raise ValueError(f"Unknown bc_type: {bc_type!r}")

    L = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
    return L, rhs_bc


def fd_residual(
    grid: Grid,
    params: ModelParams,
    mu: np.ndarray,
    V: np.ndarray,
) -> np.ndarray:
    """
    Evaluate the PDE residual (r*V_i - A_h^Dx V_i) at interior nodes i=1,...,N-1.

    Positive residual means the node satisfies r*V > A_h V
    (boundary of stopping/continuation check in policy iteration).

    Parameters
    ----------
    grid : Grid
    params : ModelParams
    mu : drift array length N+1
    V : solution array length N+1

    Returns
    -------
    res : array of length N-1 (interior nodes)
    """
    N = grid.N
    dx = grid.dx
    sig2 = params.sigma ** 2
    x = grid.x
    d = 0.5 * sig2 * x ** 2 / dx ** 2

    res = np.empty(N - 1)
    for idx, i in enumerate(range(1, N)):
        di = d[i]
        mui = mu[i]
        if mui >= 0.0:
            Ah_i = (di * (V[i - 1] - 2.0 * V[i] + V[i + 1])
                    + mui * (V[i + 1] - V[i]) / dx)
        else:
            Ah_i = (di * (V[i - 1] - 2.0 * V[i] + V[i + 1])
                    + mui * (V[i] - V[i - 1]) / dx)
        res[idx] = params.r * V[i] - Ah_i
    return res


def build_fd_system_vectorized(
    grid: Grid,
    params: ModelParams,
    mu: np.ndarray,
    bc_type: str = "robin",
) -> tuple[sp.csr_matrix, np.ndarray]:
    """
    Vectorized version of build_fd_system — avoids Python loops for speed.

    Returns
    -------
    L : (N, N) CSR matrix
    rhs_bc : (N,) right-hand side from left boundary V_0 = b
    """
    N = grid.N
    dx = grid.dx
    x = grid.x
    sig2 = params.sigma ** 2
    d = 0.5 * sig2 * x ** 2 / dx ** 2  # length N+1

    # Interior rows: i = 1, ..., N-1  →  row k = i-1, k = 0, ..., N-2
    i_int = np.arange(1, N)          # interior physical indices
    k_int = i_int - 1                # row indices in N-system
    di = d[i_int]
    mui = mu[i_int]
    abs_mu_dx = np.abs(mui) / dx

    diag_int = params.r + 2.0 * di + abs_mu_dx

    # Lower (V_{i-1}) and upper (V_{i+1}) off-diagonal coefficients
    mask_pos = mui >= 0.0
    lower = np.where(mask_pos, -di, -(di - mui / dx))
    upper = np.where(mask_pos, -(di + mui / dx), -di)

    rows_list = []
    cols_list = []
    vals_list = []
    rhs_bc = np.zeros(N)

    # Diagonal entries
    rows_list.append(k_int)
    cols_list.append(k_int)
    vals_list.append(diag_int)

    # Lower off-diagonal
    has_left = i_int > 1   # i-1 is not node 0
    at_left_bc = i_int == 1

    # Contribution from left BC (V_0 = b) to row k=0
    rhs_bc[0] -= lower[0] * params.b   # i=1 → left nbr is node 0

    # Remaining lower off-diagonals (i >= 2)
    idx_lower = k_int[has_left]
    col_lower = i_int[has_left] - 2   # column index of V_{i-1}
    rows_list.append(idx_lower)
    cols_list.append(col_lower)
    vals_list.append(lower[has_left])

    # Upper off-diagonal: ALL interior nodes i=1..N-1 have upper nbr V_{i+1}.
    # For i = N-1, upper nbr is V_N at column N-1 (solved jointly with Robin BC row).
    # NOT including it would give a wrong PDE at the last interior node.
    idx_upper = k_int                        # rows 0, ..., N-2
    col_upper = i_int                        # column index of V_{i+1}: 1, ..., N-1
    rows_list.append(idx_upper)
    cols_list.append(col_upper)
    vals_list.append(upper)

    # Right BC row
    k_bc = N - 1
    if bc_type == "robin":
        xi_minus = robin_exponent(params)
        coeff_Nm1 = -1.0
        coeff_N = 1.0 - xi_minus * dx / grid.X_max
        rows_list.append(np.array([k_bc, k_bc]))
        cols_list.append(np.array([N - 2, N - 1]))
        vals_list.append(np.array([coeff_Nm1, coeff_N]))
    elif bc_type == "dirichlet_zero":
        rows_list.append(np.array([k_bc]))
        cols_list.append(np.array([N - 1]))
        vals_list.append(np.array([1.0]))
    else:
        raise ValueError(f"Unknown bc_type: {bc_type!r}")

    rows_arr = np.concatenate([np.atleast_1d(r) for r in rows_list])
    cols_arr = np.concatenate([np.atleast_1d(c) for c in cols_list])
    vals_arr = np.concatenate([np.atleast_1d(v) for v in vals_list])

    L = sp.csr_matrix((vals_arr, (rows_arr, cols_arr)), shape=(N, N))
    return L, rhs_bc
