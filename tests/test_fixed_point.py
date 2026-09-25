"""
Tests for src/fixed_point.py — outer fixed-point equilibrium solver.

Validates: solve_equilibrium convergence, admissibility properties,
EquilibriumResult derived quantities, and paper-target comparisons on a
coarse grid for speed.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.fixed_point import EquilibriumResult, solve_equilibrium
from src.grid import Grid, make_baseline_grid
from src.primitives import BASELINE_PARAMS, ModelParams


def solve_coarse(params: ModelParams = BASELINE_PARAMS) -> EquilibriumResult:
    """Solve equilibrium on a very coarse grid (201 nodes) for fast tests."""
    grid = make_baseline_grid(params, n_nodes=201)
    return solve_equilibrium(params, grid, tol_outer=1e-10)


# ─── Convergence ─────────────────────────────────────────────────────────────

class TestConvergence:
    def test_converged_flag(self) -> None:
        res = solve_coarse()
        assert res.converged, "Outer fixed-point did not converge"

    def test_final_residual_below_tolerance(self) -> None:
        res = solve_coarse()
        assert res.residuals[-1] < 1e-10

    def test_residuals_are_decreasing_overall(self) -> None:
        res = solve_coarse()
        # After the first couple of iterations, residuals should mostly decline
        r = np.array(res.residuals)
        assert r[-1] < r[0], "Final residual must be smaller than initial"

    def test_outer_iters_reasonable(self) -> None:
        """Should converge in well under 100 iterations."""
        res = solve_coarse()
        assert res.outer_iters < 100

    def test_outer_iters_matches_residuals_length(self) -> None:
        res = solve_coarse()
        assert len(res.residuals) == res.outer_iters


# ─── Admissibility checks ─────────────────────────────────────────────────────

class TestAdmissibility:
    def test_f_geq_P_everywhere(self) -> None:
        """Admissibility: f(x) >= P(x) at all grid nodes."""
        res = solve_coarse()
        assert np.all(res.f >= res.P - 1e-10)

    def test_f_leq_b_everywhere(self) -> None:
        """f must be bounded above by b."""
        res = solve_coarse()
        assert np.all(res.f <= BASELINE_PARAMS.b + 1e-10)

    def test_f0_equals_b(self) -> None:
        """Left boundary condition f(0) = b must hold."""
        res = solve_coarse()
        assert res.f[0] == pytest.approx(BASELINE_PARAMS.b, abs=1e-10)

    def test_f_non_increasing(self) -> None:
        """Equilibrium price should be non-increasing in x."""
        res = solve_coarse()
        diffs = np.diff(res.f)
        assert np.all(diffs <= 1e-8), f"Max increase = {np.max(diffs):.2e}"

    def test_premium_non_negative(self) -> None:
        """Storage premium f - P must be non-negative (f >= P)."""
        res = solve_coarse()
        assert np.all(res.premium >= -1e-10)


# ─── Derived quantities ───────────────────────────────────────────────────────

class TestDerivedQuantities:
    def test_x_star_positive(self) -> None:
        """Selling threshold must be positive."""
        res = solve_coarse()
        assert res.x_star > 0.0

    def test_y_star_positive(self) -> None:
        res = solve_coarse()
        assert res.y_star > 0.0

    def test_y_star_in_unit_interval(self) -> None:
        """Normalized threshold y* = ax*/b should be a small fraction < 1."""
        res = solve_coarse()
        assert 0.0 < res.y_star < 1.0

    def test_p_star_close_to_b(self) -> None:
        """Threshold price p*/b should be close to 1 (near-b selling threshold)."""
        res = solve_coarse()
        assert res.p_star / BASELINE_PARAMS.b > 0.90

    def test_premium_at_y0(self) -> None:
        """Premium at y=0 (x=0) is f(0) - P(0) = b - b = 0."""
        res = solve_coarse()
        assert res.premium[0] == pytest.approx(0.0, abs=1e-10)

    def test_normalized_premium_bounds(self) -> None:
        """Normalized premium (f-P)/b in [0, 1]."""
        res = solve_coarse()
        assert np.all(res.normalized_premium >= -1e-10)
        assert np.all(res.normalized_premium <= 1.0 + 1e-10)

    def test_normalized_f_in_unit_interval(self) -> None:
        """f/b should be in [0, 1] since 0 <= f <= b."""
        res = solve_coarse()
        assert np.all(res.normalized_f >= -1e-10)
        assert np.all(res.normalized_f <= 1.0 + 1e-10)


# ─── Paper target comparisons (coarse grid) ───────────────────────────────────

class TestPaperTargets:
    def test_x_star_in_expected_range(self) -> None:
        """Coarse-grid x* should be near the paper's reported baseline range."""
        res = solve_coarse()
        # 201-node grid may give x* around 0.14–0.20; paper fine-grid target ≈ 0.18
        assert 0.05 < res.x_star < 0.35

    def test_y_star_in_expected_range(self) -> None:
        res = solve_coarse()
        assert 0.01 < res.y_star < 0.10

    def test_premium_positive_beyond_fundamental_support(self) -> None:
        """Positive continuation value at y=1 (x=b/a=4) where P=0."""
        res = solve_coarse()
        grid = make_baseline_grid(BASELINE_PARAMS, n_nodes=201)
        # Find node closest to x = b/a = 4.0
        idx = np.argmin(np.abs(grid.x - BASELINE_PARAMS.scale))
        assert res.f[idx] > 0.01, "Continuation value at y=1 must be positive"

    def test_continuation_value_in_zero_fundamental_region(self) -> None:
        """Beyond x=b/a, P=0 but f should remain positive."""
        res = solve_coarse()
        grid = make_baseline_grid(BASELINE_PARAMS, n_nodes=201)
        beyond_idx = int(BASELINE_PARAMS.scale / grid.dx) + 5
        assert res.f[beyond_idx] > 0.0


# ─── Comparative statics ordering ────────────────────────────────────────────

class TestComparativeStaticsOrdering:
    def test_higher_r_reduces_waiting_value(self) -> None:
        """Higher discount rate r reduces the storage premium at y=1."""
        grid = make_baseline_grid(BASELINE_PARAMS, n_nodes=201)
        idx_y1 = int(BASELINE_PARAMS.scale / grid.dx)

        res_low_r = solve_equilibrium(ModelParams(r=0.02), grid, tol_outer=1e-10)
        res_high_r = solve_equilibrium(ModelParams(r=0.10), grid, tol_outer=1e-10)

        prem_low = res_low_r.normalized_premium[idx_y1]
        prem_high = res_high_r.normalized_premium[idx_y1]
        assert prem_low > prem_high, (
            f"Expected premium(r=0.02) > premium(r=0.10), got {prem_low:.4f} <= {prem_high:.4f}"
        )

    def test_higher_sigma_raises_storage_premium(self) -> None:
        """Higher volatility sigma increases option value and storage premium."""
        grid = make_baseline_grid(BASELINE_PARAMS, n_nodes=201)
        idx_y1 = int(BASELINE_PARAMS.scale / grid.dx)

        res_low_sig = solve_equilibrium(ModelParams(sigma=0.10), grid, tol_outer=1e-10)
        res_high_sig = solve_equilibrium(ModelParams(sigma=0.50), grid, tol_outer=1e-10)

        prem_low = res_low_sig.normalized_premium[idx_y1]
        prem_high = res_high_sig.normalized_premium[idx_y1]
        assert prem_high > prem_low, (
            f"Expected premium(sigma=0.50) > premium(sigma=0.10), got {prem_high:.4f} <= {prem_low:.4f}"
        )
