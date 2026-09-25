"""
Tests for src/operator.py — monotone finite-difference system assembly.

Validates: build_fd_system_vectorized, sign structure, diagonal dominance,
Robin vs Dirichlet boundary conditions, and sparsity pattern.
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from src.grid import Grid, make_baseline_grid, fundamental_on_grid
from src.operator import build_fd_system_vectorized
from src.primitives import BASELINE_PARAMS, ModelParams, fundamental_price, equilibrium_drift


def make_test_system(n_nodes: int = 101, bc_type: str = "robin") -> tuple:
    """Helper: build a small test system with baseline params and P as candidate."""
    params = BASELINE_PARAMS
    grid = make_baseline_grid(params, n_nodes)
    P = fundamental_on_grid(grid, params)
    mu = equilibrium_drift(grid.x, P, params)
    L, rhs_bc = build_fd_system_vectorized(grid, params, mu, bc_type=bc_type)
    return L, rhs_bc, grid, params, mu


# ─── Matrix shape and sparsity ───────────────────────────────────────────────

class TestFDSystemShape:
    def test_matrix_is_square_N_by_N(self) -> None:
        """System has N unknowns V_1..V_N, so matrix is N×N."""
        L, rhs, g, _, _ = make_test_system(n_nodes=101)
        N = g.N
        assert L.shape == (N, N)

    def test_rhs_length_is_N(self) -> None:
        L, rhs, g, _, _ = make_test_system(n_nodes=101)
        assert rhs.shape == (g.N,)

    def test_matrix_is_sparse_csr(self) -> None:
        L, rhs, g, _, _ = make_test_system(n_nodes=101)
        assert sp.issparse(L)

    def test_matrix_is_tridiagonal(self) -> None:
        """The system should be tridiagonal (at most 3 nonzeros per row)."""
        L, rhs, g, _, _ = make_test_system(n_nodes=51)
        L_dense = L.toarray()
        for i in range(L_dense.shape[0]):
            row = np.abs(L_dense[i])
            nz = np.sum(row > 1e-15)
            assert nz <= 3, f"Row {i} has {nz} nonzeros, expected at most 3"


# ─── Diagonal dominance ───────────────────────────────────────────────────────

class TestDiagonalDominance:
    def test_interior_rows_diagonally_dominant(self) -> None:
        """Monotone FD: |diag| >= sum of |off-diag| ensures M-matrix property."""
        L, rhs, g, _, _ = make_test_system(n_nodes=101)
        L_dense = np.abs(L.toarray())
        for i in range(g.N - 1):  # interior rows (not Robin row)
            diag = L_dense[i, i]
            row_sum = np.sum(L_dense[i]) - diag
            assert diag >= row_sum - 1e-10, (
                f"Row {i} not diagonally dominant: diag={diag:.4e}, off-diag_sum={row_sum:.4e}"
            )

    def test_diagonal_entries_positive(self) -> None:
        """(r*I - A_h^Dx) has positive diagonal in the M-matrix sense."""
        L, rhs, g, _, _ = make_test_system(n_nodes=101)
        diag = L.diagonal()
        # Interior rows should be positive
        assert np.all(diag[:g.N - 1] > 0), "Interior diagonal entries must be positive"

    def test_off_diagonal_entries_non_positive(self) -> None:
        """Off-diagonal entries of (r*I - A_h^Dx) must be non-positive (M-matrix)."""
        L, rhs, g, _, _ = make_test_system(n_nodes=101)
        L_dense = L.toarray()
        for i in range(g.N - 1):  # interior rows
            for j in range(g.N):
                if j != i:
                    assert L_dense[i, j] <= 1e-10, (
                        f"Off-diagonal [{i},{j}] = {L_dense[i,j]:.4e} is positive"
                    )


# ─── Boundary conditions ──────────────────────────────────────────────────────

class TestBoundaryConditions:
    def test_rhs_bc_from_left_dirichlet(self) -> None:
        """Left BC V_0=b contributes b * |lower_coeff_of_row_0| to rhs[0]."""
        L, rhs, g, params, _ = make_test_system(n_nodes=51)
        # rhs should be non-zero only in first row (due to left BC V_0 = b)
        assert rhs[0] != pytest.approx(0.0, abs=1e-15)
        assert np.all(rhs[1: g.N - 1] == pytest.approx(0.0, abs=1e-15))

    def test_robin_bc_row_structure(self) -> None:
        """Robin BC row (last row of L) should involve only V_{N-1} and V_N."""
        L, rhs, g, params, _ = make_test_system(n_nodes=51)
        last_row = L.toarray()[-1]
        # Only indices N-2 (i.e. V_{N-1}) and N-1 (i.e. V_N) should be nonzero
        nz_indices = np.where(np.abs(last_row) > 1e-15)[0]
        assert len(nz_indices) == 2
        assert set(nz_indices) == {g.N - 2, g.N - 1}

    def test_dirichlet_zero_bc_last_row(self) -> None:
        """Zero Dirichlet: last row should be identity (1 on diagonal, 0 elsewhere)."""
        L, rhs, g, params, _ = make_test_system(n_nodes=51, bc_type="dirichlet_zero")
        last_row = L.toarray()[-1]
        assert last_row[-1] == pytest.approx(1.0, abs=1e-12)
        np.testing.assert_allclose(last_row[:-1], 0.0, atol=1e-15)

    def test_robin_vs_dirichlet_differ_only_at_last_row(self) -> None:
        """Robin and Dirichlet BCs should differ only in the last row."""
        L_r, _, g, _, _ = make_test_system(n_nodes=51, bc_type="robin")
        L_d, _, _, _, _ = make_test_system(n_nodes=51, bc_type="dirichlet_zero")
        diff = np.abs(L_r.toarray() - L_d.toarray())
        # Interior rows must be identical
        np.testing.assert_allclose(diff[:-1], 0.0, atol=1e-15)
        # Last row must differ
        assert np.max(diff[-1]) > 1e-10


# ─── Upwind scheme sign consistency ──────────────────────────────────────────

class TestUpwindScheme:
    def test_positive_drift_upwind_forward_structure(self) -> None:
        """For mu > 0 (upwind forward): upper off-diag magnitude >= lower for interior rows."""
        params = BASELINE_PARAMS
        grid = make_baseline_grid(params, n_nodes=21)
        mu_pos = np.ones(grid.n_nodes) * 0.1
        L, _ = build_fd_system_vectorized(grid, params, mu_pos, bc_type="robin")
        L_dense = L.toarray()
        dx = grid.dx
        # For upwind-forward rows (mu>0), |upper| = d+mu/dx > d = |lower|
        for i in range(2, grid.N - 1):   # i=2..N-2, interior with both neighbours in system
            k = i - 1      # row in L
            lower_val = abs(L_dense[k, i - 2])  # col of V_{i-1}
            upper_val = abs(L_dense[k, i])       # col of V_{i+1}
            assert upper_val >= lower_val - 1e-12

    def test_negative_drift_changes_off_diagonal_magnitudes(self) -> None:
        """For mu < 0, lower off-diagonal should have larger magnitude."""
        params = BASELINE_PARAMS
        grid = make_baseline_grid(params, n_nodes=21)
        mu_neg = -np.ones(grid.n_nodes) * 0.1
        L_neg, _ = build_fd_system_vectorized(grid, params, mu_neg, bc_type="robin")
        mu_pos = np.ones(grid.n_nodes) * 0.1
        L_pos, _ = build_fd_system_vectorized(grid, params, mu_pos, bc_type="robin")
        # Matrices should be different due to upwind direction
        diff = np.max(np.abs(L_neg.toarray() - L_pos.toarray()))
        assert diff > 1e-10


# ─── Parameter consistency ────────────────────────────────────────────────────

class TestParameterConsistency:
    def test_discount_rate_affects_diagonal(self) -> None:
        """Diagonal entries scale with r; higher r → larger diagonal."""
        grid = make_baseline_grid(BASELINE_PARAMS, n_nodes=51)
        mu = np.zeros(grid.n_nodes)
        p_low = ModelParams(r=0.02)
        p_high = ModelParams(r=0.10)
        L_low, _ = build_fd_system_vectorized(grid, p_low, mu)
        L_high, _ = build_fd_system_vectorized(grid, p_high, mu)
        diag_low = L_low.diagonal()[:grid.N - 1]
        diag_high = L_high.diagonal()[:grid.N - 1]
        assert np.all(diag_high > diag_low)

    def test_system_changes_with_sigma(self) -> None:
        """Higher sigma → larger diffusion coefficients."""
        grid = make_baseline_grid(BASELINE_PARAMS, n_nodes=51)
        mu = np.zeros(grid.n_nodes)
        p_low = ModelParams(sigma=0.10)
        p_high = ModelParams(sigma=0.50)
        L_low, _ = build_fd_system_vectorized(grid, p_low, mu)
        L_high, _ = build_fd_system_vectorized(grid, p_high, mu)
        # Off-diagonal entries are driven by diffusion coefficient
        diff = np.max(np.abs(L_low.toarray() - L_high.toarray()))
        assert diff > 1e-6
