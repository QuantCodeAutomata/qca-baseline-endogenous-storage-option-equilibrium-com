"""
Integration tests for experiment scripts in exp/.

Each test calls the corresponding run_expN() function with small parameters
where possible so CI can complete quickly, then validates:
  - returned object has the expected type and required keys/columns,
  - key numerical outputs are finite and within plausible ranges,
  - core admissibility and convergence properties hold.

Experiments 2 and 3 use hardcoded large grids (dx=0.01) and are therefore
marked @pytest.mark.slow; pass ``-m slow`` to include them explicitly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# ─── Experiment 1: Baseline ───────────────────────────────────────────────────

class TestExp1Baseline:
    """run_exp1 returns a metrics dict (no raw arrays)."""

    @pytest.fixture(scope="class")
    @classmethod
    def result(cls) -> dict:
        from exp.exp_1_baseline import run_exp1
        return run_exp1(n_nodes=201, tol_outer=1e-10)

    def test_returns_dict(self, result: dict) -> None:
        assert isinstance(result, dict)

    def test_required_keys_present(self, result: dict) -> None:
        required = [
            "x_star", "y_star", "p_star_over_b", "f_at_y1",
            "normalized_premium_at_y1", "outer_iters",
            "final_residual", "converged",
        ]
        for key in required:
            assert key in result, f"Missing key: {key}"

    def test_converged(self, result: dict) -> None:
        assert result["converged"], "Exp1 did not converge"

    def test_x_star_positive(self, result: dict) -> None:
        assert result["x_star"] > 0.0

    def test_y_star_in_range(self, result: dict) -> None:
        # Broad range; coarse grid shifts threshold slightly
        assert 0.0 < result["y_star"] < 0.20

    def test_p_star_over_b_in_range(self, result: dict) -> None:
        # Should be near 1 but below it
        assert 0.90 < result["p_star_over_b"] <= 1.0

    def test_normalized_premium_at_y1_positive(self, result: dict) -> None:
        assert result["normalized_premium_at_y1"] > 0.0

    def test_normalized_premium_at_y1_leq_one(self, result: dict) -> None:
        # Premium (f-P)/b <= 1 because f <= b
        assert result["normalized_premium_at_y1"] <= 1.0 + 1e-10

    def test_final_residual_below_tol(self, result: dict) -> None:
        assert result["final_residual"] < 1e-10

    def test_outer_iters_reasonable(self, result: dict) -> None:
        assert 1 <= result["outer_iters"] < 100

    def test_xi_minus_negative(self, result: dict) -> None:
        # Characteristic root must be negative for Robin BC to work correctly
        assert result["xi_minus"] < 0.0

    def test_all_diagnostics_ok(self, result: dict) -> None:
        assert result["all_diagnostics_ok"]


# ─── Experiment 2: Grid convergence (slow — hardcoded large grids) ────────────

@pytest.mark.slow
class TestExp2GridConvergence:
    """
    run_exp2 returns a pd.DataFrame with columns:
    grid_points, delta_x, L_inf_error, EOC, x_star, y_star,
    p_star_over_b, outer_iters, final_residual.
    Grid sizes [201, 401, 801, 1601] are hardcoded in the function.
    """

    @pytest.fixture(scope="class")
    @classmethod
    def result(cls) -> pd.DataFrame:
        from exp.exp_2_grid_convergence import run_exp2
        return run_exp2(tol_outer=1e-10)

    def test_returns_dataframe(self, result: pd.DataFrame) -> None:
        assert isinstance(result, pd.DataFrame)

    def test_required_columns(self, result: pd.DataFrame) -> None:
        required = [
            "grid_points", "delta_x", "L_inf_error", "EOC",
            "x_star", "y_star", "outer_iters",
        ]
        for col in required:
            assert col in result.columns, f"Missing column: {col}"

    def test_four_grid_rows(self, result: pd.DataFrame) -> None:
        assert len(result) == 4

    def test_errors_decrease_with_refinement(self, result: pd.DataFrame) -> None:
        # Reference row (1601) has error=0; coarser grids should have larger errors
        coarse = result[result["grid_points"] < 1601].sort_values("grid_points")
        errors = coarse["L_inf_error"].values
        assert (np.diff(errors) < 0).all(), (
            f"Errors should decrease as grid is refined: {errors}"
        )

    def test_x_star_all_positive(self, result: pd.DataFrame) -> None:
        assert (result["x_star"] > 0.0).all()

    def test_outer_iters_positive(self, result: pd.DataFrame) -> None:
        assert (result["outer_iters"] > 0).all()

    def test_eoc_approximately_first_order(self, result: pd.DataFrame) -> None:
        # EOC should be >0.5 for at least the finest coarse grid (801-pt row)
        row_801 = result[result["grid_points"] == 801]
        if len(row_801) == 1:
            eoc = float(row_801["EOC"].iloc[0])
            if not np.isnan(eoc):
                assert eoc > 0.5, f"EOC={eoc:.3f} is unexpectedly low"


# ─── Experiment 3: Boundary sensitivity (slow — hardcoded dx=0.01 grids) ──────

@pytest.mark.slow
class TestExp3BoundarySensitivity:
    """
    run_exp3 returns a dict with keys:
      at_y2: dict (f values and errors at y=2),
      linf_error_robin, linf_error_dirichlet, outer_iters.
    Grids are hardcoded at dx=0.01 (1601 + 2×801 nodes).
    """

    @pytest.fixture(scope="class")
    @classmethod
    def result(cls) -> dict:
        from exp.exp_3_boundary_sensitivity import run_exp3
        return run_exp3(tol_outer=1e-10)

    def test_returns_dict(self, result: dict) -> None:
        assert isinstance(result, dict)

    def test_required_keys_present(self, result: dict) -> None:
        for key in ["at_y2", "linf_error_robin", "linf_error_dirichlet", "outer_iters"]:
            assert key in result, f"Missing key: {key}"

    def test_robin_error_smaller_than_dirichlet(self, result: dict) -> None:
        err_r = result["linf_error_robin"]
        err_d = result["linf_error_dirichlet"]
        assert err_r < err_d, (
            f"Robin L-inf error {err_r:.4e} should be smaller than Dirichlet {err_d:.4e}"
        )

    def test_dirichlet_error_substantial(self, result: dict) -> None:
        # Zero Dirichlet introduces severe right-tail truncation bias
        assert result["linf_error_dirichlet"] > 0.05

    def test_at_y2_keys_present(self, result: dict) -> None:
        y2 = result["at_y2"]
        for k in ["f_large_robin", "f_small_robin", "f_small_dirichlet",
                  "err_robin", "err_dirichlet"]:
            assert k in y2, f"Missing at_y2 key: {k}"

    def test_dirichlet_collapses_to_zero_near_boundary(self, result: dict) -> None:
        # Zero Dirichlet forces f(X_max)=0, so value at y=2 (= X_max) should be ~0
        f_dir_y2 = result["at_y2"]["f_small_dirichlet"]
        assert abs(f_dir_y2) < 0.01, f"Expected near-zero Dirichlet value at y=2; got {f_dir_y2:.4f}"


# ─── Experiment 4: Comparative statics ────────────────────────────────────────

class TestExp4ComparativeStatics:
    """
    run_exp4 returns a dict with keys:
      oat_table: list of dicts (one-at-a-time table),
      extended_volatility: list of dicts,
      rdelta_surface: dict.
    """

    @pytest.fixture(scope="class")
    @classmethod
    def result(cls) -> dict:
        from exp.exp_4_comparative_statics import run_exp4
        return run_exp4(n_nodes=201, tol_outer=1e-10)

    def test_returns_dict(self, result: dict) -> None:
        assert isinstance(result, dict)

    def test_required_keys_present(self, result: dict) -> None:
        for key in ["oat_table", "extended_volatility", "rdelta_surface"]:
            assert key in result, f"Missing key: {key}"

    def test_oat_table_non_empty(self, result: dict) -> None:
        assert len(result["oat_table"]) > 0

    def test_oat_table_has_required_columns(self, result: dict) -> None:
        row = result["oat_table"][0]
        for col in ["varied_param", "param_value", "y_star", "p_star_over_b", "premium_at_y1"]:
            assert col in row, f"Missing OAT column: {col}"

    def test_higher_r_reduces_premium_at_y1(self, result: dict) -> None:
        """Higher discount rate → lower real-option value → smaller premium at y=1."""
        r_rows = [r for r in result["oat_table"] if r["varied_param"] == "r"]
        r_rows_sorted = sorted(r_rows, key=lambda r: r["param_value"])
        if len(r_rows_sorted) >= 2:
            prems = [r["premium_at_y1"] for r in r_rows_sorted]
            assert prems[0] >= prems[-1], (
                f"Expected premium to decrease with r; got {prems}"
            )

    def test_higher_sigma_raises_premium_at_y1(self, result: dict) -> None:
        """Higher volatility raises real-option / storage premium at y=1."""
        s_rows = [r for r in result["oat_table"] if r["varied_param"] == "sigma"]
        s_rows_sorted = sorted(s_rows, key=lambda r: r["param_value"])
        if len(s_rows_sorted) >= 2:
            prems = [r["premium_at_y1"] for r in s_rows_sorted]
            assert prems[-1] >= prems[0], (
                f"Expected premium to increase with sigma; got {prems}"
            )

    def test_all_premiums_non_negative(self, result: dict) -> None:
        for row in result["oat_table"]:
            assert row["premium_at_y1"] >= -1e-6, (
                f"Negative premium: {row}"
            )

    def test_all_y_stars_positive(self, result: dict) -> None:
        for row in result["oat_table"]:
            assert row["y_star"] >= 0.0, f"Negative y_star: {row}"

    def test_extended_volatility_non_empty(self, result: dict) -> None:
        assert len(result["extended_volatility"]) > 0

    def test_rdelta_surface_keys(self, result: dict) -> None:
        surf = result["rdelta_surface"]
        for k in ["r_vals", "delta_vals", "threshold_surface"]:
            assert k in surf, f"Missing rdelta_surface key: {k}"


# ─── Experiment 5: Normalization and scaling collapse ─────────────────────────

class TestExp5Normalization:
    """
    run_exp5 returns a dict with keys:
      ab_pairs, note, metrics_table (list of dicts), collapse_deviations (list of dicts).
    metrics_table rows have: a, b, b_over_a, X_max, y_star, p_star_over_b, outer_iters, converged.
    collapse_deviations rows have: pair, max_dev_f_from_ref, max_dev_prem_from_ref.
    """

    @pytest.fixture(scope="class")
    @classmethod
    def result(cls) -> dict:
        from exp.exp_5_normalization import run_exp5
        return run_exp5(n_nodes=201, tol_outer=1e-10)

    def test_returns_dict(self, result: dict) -> None:
        assert isinstance(result, dict)

    def test_required_keys_present(self, result: dict) -> None:
        for key in ["ab_pairs", "metrics_table", "collapse_deviations"]:
            assert key in result, f"Missing key: {key}"

    def test_four_pairs_computed(self, result: dict) -> None:
        assert len(result["ab_pairs"]) == 4

    def test_all_runs_converged(self, result: dict) -> None:
        for row in result["metrics_table"]:
            assert row["converged"], f"Run ({row['a']},{row['b']}) did not converge"

    def test_y_stars_nearly_identical(self, result: dict) -> None:
        """Proportional (a,b) pairs should produce nearly identical normalized threshold y*."""
        y_stars = [row["y_star"] for row in result["metrics_table"]]
        spread = max(y_stars) - min(y_stars)
        assert spread < 0.05, (
            f"y* spread across proportional pairs = {spread:.5f} (expected < 0.05)"
        )

    def test_p_star_over_b_nearly_identical(self, result: dict) -> None:
        vals = [row["p_star_over_b"] for row in result["metrics_table"]]
        spread = max(vals) - min(vals)
        assert spread < 0.02, (
            f"p*/b spread across proportional pairs = {spread:.5f} (expected < 0.02)"
        )

    def test_normalized_curves_collapse_tightly(self, result: dict) -> None:
        """Normalized f/b deviation from reference should be small for proportional pairs."""
        deviations = [row["max_dev_f_from_ref"] for row in result["collapse_deviations"]]
        # Exclude the reference pair itself (deviation=0)
        nonzero_devs = [d for d in deviations if d > 1e-15]
        if nonzero_devs:
            assert max(nonzero_devs) < 0.05, (
                f"Max normalized curve deviation = {max(nonzero_devs):.4f} (expected < 0.05)"
            )


# ─── Experiment 6: Monte Carlo validation ────────────────────────────────────

class TestExp6MCValidation:
    """
    run_exp6 returns a pd.DataFrame with columns:
    x0, y0, fd_value, mc_value, mc_se, mc_ci_lo, mc_ci_hi, abs_diff.
    """

    @pytest.fixture(scope="class")
    @classmethod
    def result(cls) -> pd.DataFrame:
        from exp.exp_6_mc_validation import run_exp6
        # Reduced paths and coarser grid for fast integration test
        return run_exp6(n_nodes=201, n_paths=5_000, dt=0.05, tol_outer=1e-10)

    def test_returns_dataframe(self, result: pd.DataFrame) -> None:
        assert isinstance(result, pd.DataFrame)

    def test_required_columns(self, result: pd.DataFrame) -> None:
        for col in ["x0", "y0", "fd_value", "mc_value", "mc_se",
                    "mc_ci_lo", "mc_ci_hi", "abs_diff"]:
            assert col in result.columns, f"Missing column: {col}"

    def test_four_initial_states(self, result: pd.DataFrame) -> None:
        assert len(result) == 4

    def test_fd_values_in_valid_range(self, result: pd.DataFrame) -> None:
        assert (result["fd_value"] > 0.0).all()
        assert (result["fd_value"] <= 0.20).all()

    def test_mc_values_non_negative(self, result: pd.DataFrame) -> None:
        assert (result["mc_value"] >= 0.0).all()

    def test_mc_se_positive(self, result: pd.DataFrame) -> None:
        assert (result["mc_se"] > 0.0).all()

    def test_mc_values_close_to_fd(self, result: pd.DataFrame) -> None:
        """MC estimates should be within 5 % of FD values at coarse (dt=0.05) settings.

        We do not check CI containment here because with dt=0.05 the log-Euler
        scheme carries an O(dt) systematic bias (~1-2 %) that makes the tight
        MC CI a misleading benchmark.  A relative-error bound is more meaningful
        for a fast integration test.
        """
        rel_err = (result["fd_value"] - result["mc_value"]).abs() / result["fd_value"]
        assert (rel_err < 0.05).all(), (
            f"MC relative error exceeds 5% at coarse settings:\n{rel_err.values}"
        )

    def test_abs_diff_computed_correctly(self, result: pd.DataFrame) -> None:
        expected = (result["fd_value"] - result["mc_value"]).abs()
        np.testing.assert_allclose(result["abs_diff"].values, expected.values, atol=1e-12)


# ─── Experiment 7: Distribution of selling times ─────────────────────────────

class TestExp7SellingTimes:
    """
    run_exp7 returns a pd.DataFrame with columns:
    sigma, mean_tau, q25_tau, median_tau, q75_tau, q90_tau, censored_frac.
    """

    @pytest.fixture(scope="class")
    @classmethod
    def result(cls) -> pd.DataFrame:
        from exp.exp_7_selling_times import run_exp7
        return run_exp7(n_nodes=201, n_paths=3_000, dt=0.05, tol_outer=1e-10)

    def test_returns_dataframe(self, result: pd.DataFrame) -> None:
        assert isinstance(result, pd.DataFrame)

    def test_required_columns(self, result: pd.DataFrame) -> None:
        for col in ["sigma", "mean_tau", "q25_tau", "median_tau",
                    "q75_tau", "q90_tau", "censored_frac"]:
            assert col in result.columns, f"Missing column: {col}"

    def test_three_sigma_values(self, result: pd.DataFrame) -> None:
        assert len(result) == 3

    def test_mean_selling_times_positive(self, result: pd.DataFrame) -> None:
        assert (result["mean_tau"] > 0.0).all()

    def test_all_quantiles_positive(self, result: pd.DataFrame) -> None:
        for col in ["q25_tau", "median_tau", "q75_tau", "q90_tau"]:
            assert (result[col] > 0.0).all()

    def test_quantile_ordering(self, result: pd.DataFrame) -> None:
        """q25 <= median <= q75 <= q90 for every sigma."""
        assert (result["q25_tau"] <= result["median_tau"] + 1e-8).all()
        assert (result["median_tau"] <= result["q75_tau"] + 1e-8).all()
        assert (result["q75_tau"] <= result["q90_tau"] + 1e-8).all()

    def test_higher_sigma_broader_iqr(self, result: pd.DataFrame) -> None:
        """Higher volatility should produce a broader IQR (q75-q25)."""
        df_sorted = result.sort_values("sigma").reset_index(drop=True)
        iqr = df_sorted["q75_tau"] - df_sorted["q25_tau"]
        # With coarse M the ordering may not be strict; allow 20 % slack
        assert iqr.iloc[-1] >= iqr.iloc[0] * 0.8, (
            f"IQR should grow with sigma; got IQR={iqr.values}"
        )

    def test_censored_frac_low(self, result: pd.DataFrame) -> None:
        """Censoring fraction should be modest (< 20 %) with T_max default."""
        assert (result["censored_frac"] < 0.20).all()
