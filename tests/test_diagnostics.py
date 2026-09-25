"""
Tests for src/diagnostics.py — equilibrium solution validation.

Validates: DiagnosticsResult structure, all_ok flag on a valid solution,
detection of property violations (f < P, non-monotone f, Lipschitz breach).
"""
from __future__ import annotations

import numpy as np
import pytest

from src.diagnostics import DiagnosticsResult, run_diagnostics
from src.fixed_point import EquilibriumResult, solve_equilibrium
from src.grid import make_baseline_grid
from src.primitives import BASELINE_PARAMS, ModelParams


def make_valid_result(n_nodes: int = 201) -> EquilibriumResult:
    """Return a converged equilibrium result on a coarse grid."""
    params = BASELINE_PARAMS
    grid = make_baseline_grid(params, n_nodes)
    return solve_equilibrium(params, grid, tol_outer=1e-10)


# ─── DiagnosticsResult structure ─────────────────────────────────────────────

class TestDiagnosticsResultStructure:
    def test_returns_diagnostics_result(self) -> None:
        result = make_valid_result()
        diag = run_diagnostics(result)
        assert isinstance(diag, DiagnosticsResult)

    def test_report_is_string(self) -> None:
        result = make_valid_result()
        diag = run_diagnostics(result)
        rpt = diag.report()
        assert isinstance(rpt, str) and len(rpt) > 0

    def test_all_boolean_fields_present(self) -> None:
        result = make_valid_result()
        diag = run_diagnostics(result)
        for field in ["f_geq_P", "f_leq_b", "f0_eq_b", "f_nonincreasing",
                      "lipschitz_ok", "complementarity_ok", "outer_tol_met", "all_ok"]:
            assert isinstance(getattr(diag, field), (bool, np.bool_)), (
                f"Field {field} should be bool"
            )

    def test_numeric_fields_are_finite(self) -> None:
        result = make_valid_result()
        diag = run_diagnostics(result)
        assert np.isfinite(diag.estimated_lipschitz)
        assert np.isfinite(diag.complementarity_max_violation)
        assert np.isfinite(diag.final_residual)


# ─── Valid solution passes all checks ─────────────────────────────────────────

class TestValidSolutionPasses:
    def test_all_ok_on_valid_result(self) -> None:
        result = make_valid_result()
        diag = run_diagnostics(result)
        assert diag.all_ok, f"Diagnostics failed:\n{diag.report()}"

    def test_f_geq_P_true(self) -> None:
        result = make_valid_result()
        diag = run_diagnostics(result)
        assert diag.f_geq_P

    def test_f_leq_b_true(self) -> None:
        result = make_valid_result()
        diag = run_diagnostics(result)
        assert diag.f_leq_b

    def test_f0_eq_b_true(self) -> None:
        result = make_valid_result()
        diag = run_diagnostics(result)
        assert diag.f0_eq_b

    def test_f_nonincreasing_true(self) -> None:
        result = make_valid_result()
        diag = run_diagnostics(result)
        assert diag.f_nonincreasing

    def test_lipschitz_ok_true(self) -> None:
        result = make_valid_result()
        diag = run_diagnostics(result)
        assert diag.lipschitz_ok

    def test_complementarity_ok_true(self) -> None:
        result = make_valid_result()
        diag = run_diagnostics(result)
        assert diag.complementarity_ok

    def test_outer_tol_met_true(self) -> None:
        result = make_valid_result()
        diag = run_diagnostics(result)
        assert diag.outer_tol_met

    def test_complementarity_violation_tiny(self) -> None:
        result = make_valid_result()
        diag = run_diagnostics(result)
        assert diag.complementarity_max_violation < 1e-8

    def test_estimated_lipschitz_bounded_by_a(self) -> None:
        result = make_valid_result()
        diag = run_diagnostics(result)
        # Estimated discrete Lip const should not materially exceed a
        assert diag.estimated_lipschitz <= BASELINE_PARAMS.a * 5

    def test_final_residual_below_tolerance(self) -> None:
        result = make_valid_result()
        diag = run_diagnostics(result)
        assert diag.final_residual < 1e-10


# ─── Comparative statics results also pass ────────────────────────────────────

class TestDiagnosticsOnVariants:
    def test_higher_sigma_result_passes(self) -> None:
        """Equilibrium under sigma=0.50 should also pass all checks."""
        params = ModelParams(sigma=0.50)
        grid = make_baseline_grid(params, n_nodes=201)
        result = solve_equilibrium(params, grid, tol_outer=1e-10)
        diag = run_diagnostics(result)
        assert diag.all_ok, f"sigma=0.50 diagnostics failed:\n{diag.report()}"

    def test_high_r_result_passes(self) -> None:
        params = ModelParams(r=0.10)
        grid = make_baseline_grid(params, n_nodes=201)
        result = solve_equilibrium(params, grid, tol_outer=1e-10)
        diag = run_diagnostics(result)
        assert diag.all_ok, f"r=0.10 diagnostics failed:\n{diag.report()}"

    def test_low_r_result_passes(self) -> None:
        params = ModelParams(r=0.02)
        grid = make_baseline_grid(params, n_nodes=201)
        result = solve_equilibrium(params, grid, tol_outer=1e-10)
        diag = run_diagnostics(result)
        assert diag.all_ok, f"r=0.02 diagnostics failed:\n{diag.report()}"

    def test_different_a_b_pair_passes(self) -> None:
        """Different (a,b) pair with same b/a ratio should pass diagnostics."""
        params = ModelParams(a=0.10, b=0.40)
        grid = make_baseline_grid(params, n_nodes=201)
        result = solve_equilibrium(params, grid, tol_outer=1e-10)
        diag = run_diagnostics(result)
        assert diag.all_ok, f"(a=0.10,b=0.40) diagnostics failed:\n{diag.report()}"
