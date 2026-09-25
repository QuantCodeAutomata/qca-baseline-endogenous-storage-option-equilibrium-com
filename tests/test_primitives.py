"""
Tests for src/primitives.py — economic primitives of the storage-option model.

Validates: ModelParams, fundamental_price, generalized_inverse, project_price,
equilibrium_drift, robin_exponent, normalized_state.
"""
from __future__ import annotations

import math
import numpy as np
import pytest

from src.primitives import (
    BASELINE_PARAMS,
    ModelParams,
    equilibrium_drift,
    fundamental_price,
    generalized_inverse,
    normalized_state,
    project_price,
    robin_exponent,
)


# ─── ModelParams ────────────────────────────────────────────────────────────

class TestModelParams:
    def test_baseline_defaults_match_paper(self) -> None:
        """Paper Table 1: a=0.05, b=0.20, r=0.05, delta=0.15, m=0, sigma=0.25."""
        p = BASELINE_PARAMS
        assert p.a == pytest.approx(0.05)
        assert p.b == pytest.approx(0.20)
        assert p.r == pytest.approx(0.05)
        assert p.delta == pytest.approx(0.15)
        assert p.m == pytest.approx(0.0)
        assert p.sigma == pytest.approx(0.25)

    def test_scale_is_b_over_a(self) -> None:
        p = BASELINE_PARAMS
        assert p.scale == pytest.approx(p.b / p.a)

    def test_baseline_scale_equals_4(self) -> None:
        """b/a = 0.20/0.05 = 4 under baseline params."""
        assert BASELINE_PARAMS.scale == pytest.approx(4.0)

    def test_custom_params(self) -> None:
        p = ModelParams(a=0.10, b=0.40, r=0.05, delta=0.15, m=0, sigma=0.25)
        assert p.scale == pytest.approx(4.0)

    def test_existence_condition_fails(self) -> None:
        """m <= r + delta must hold; violation should raise AssertionError."""
        with pytest.raises(AssertionError):
            ModelParams(a=0.05, b=0.20, r=0.05, delta=0.10, m=0.20, sigma=0.25)

    def test_negative_a_fails(self) -> None:
        with pytest.raises(AssertionError):
            ModelParams(a=-0.05, b=0.20, r=0.05, delta=0.15, m=0, sigma=0.25)

    def test_zero_sigma_fails(self) -> None:
        with pytest.raises(AssertionError):
            ModelParams(a=0.05, b=0.20, r=0.05, delta=0.15, m=0, sigma=0.0)


# ─── fundamental_price ──────────────────────────────────────────────────────

class TestFundamentalPrice:
    def test_at_zero(self) -> None:
        """P(0) = b."""
        p = BASELINE_PARAMS
        assert fundamental_price(np.array([0.0]), p)[0] == pytest.approx(p.b)

    def test_at_scale(self) -> None:
        """P(b/a) = 0."""
        p = BASELINE_PARAMS
        assert fundamental_price(np.array([p.scale]), p)[0] == pytest.approx(0.0, abs=1e-14)

    def test_linear_decreasing_below_scale(self) -> None:
        """P is linear (b - ax) for x in [0, b/a]."""
        p = BASELINE_PARAMS
        x = np.linspace(0, p.scale, 50)
        expected = p.b - p.a * x
        np.testing.assert_allclose(fundamental_price(x, p), expected, atol=1e-14)

    def test_zero_beyond_scale(self) -> None:
        """P(x) = 0 for x > b/a."""
        p = BASELINE_PARAMS
        x = np.linspace(p.scale + 0.1, 20.0, 100)
        np.testing.assert_array_equal(fundamental_price(x, p), 0.0)

    def test_non_negative(self) -> None:
        p = BASELINE_PARAMS
        x = np.linspace(0, 30, 200)
        assert np.all(fundamental_price(x, p) >= 0.0)

    def test_bounded_above_by_b(self) -> None:
        p = BASELINE_PARAMS
        x = np.linspace(0, 30, 200)
        assert np.all(fundamental_price(x, p) <= p.b + 1e-14)

    def test_single_scalar(self) -> None:
        p = BASELINE_PARAMS
        result = fundamental_price(np.array([1.0]), p)
        assert result[0] == pytest.approx(p.b - p.a * 1.0)


# ─── project_price ──────────────────────────────────────────────────────────

class TestProjectPrice:
    def test_clip_below_zero(self) -> None:
        p = BASELINE_PARAMS
        result = project_price(np.array([-0.5, -10.0]), p)
        np.testing.assert_array_equal(result, 0.0)

    def test_clip_above_b(self) -> None:
        p = BASELINE_PARAMS
        result = project_price(np.array([0.5, 100.0]), p)
        np.testing.assert_array_equal(result, p.b)

    def test_passthrough_inside(self) -> None:
        p = BASELINE_PARAMS
        x = np.array([0.0, 0.05, 0.10, 0.15, 0.20])
        np.testing.assert_allclose(project_price(x, p), x, atol=1e-14)


# ─── generalized_inverse ────────────────────────────────────────────────────

class TestGeneralizedInverse:
    def test_at_zero_price(self) -> None:
        """Q(0) = b/a (maximum inventory demand)."""
        p = BASELINE_PARAMS
        assert generalized_inverse(np.array([0.0]), p)[0] == pytest.approx(p.b / p.a)

    def test_at_b_price(self) -> None:
        """Q(b) = 0."""
        p = BASELINE_PARAMS
        assert generalized_inverse(np.array([p.b]), p)[0] == pytest.approx(0.0, abs=1e-14)

    def test_inverse_of_fundamental_price(self) -> None:
        """For p in [0, b]: Q(P(x)) should recover x when x in [0, b/a]."""
        p = BASELINE_PARAMS
        x = np.linspace(0, p.scale, 50)
        prices = fundamental_price(x, p)
        recovered = generalized_inverse(prices, p)
        np.testing.assert_allclose(recovered, x, atol=1e-14)

    def test_non_negative(self) -> None:
        p = BASELINE_PARAMS
        prices = np.linspace(-1, 1, 100)
        result = generalized_inverse(prices, p)
        assert np.all(result >= 0.0)

    def test_above_b_clips_to_zero_demand(self) -> None:
        """Q(p > b) = Q(b) = 0."""
        p = BASELINE_PARAMS
        result = generalized_inverse(np.array([p.b + 0.1, p.b + 10.0]), p)
        np.testing.assert_array_equal(result, 0.0)


# ─── equilibrium_drift ──────────────────────────────────────────────────────

class TestEquilibriumDrift:
    def test_drift_at_zero_inventory(self) -> None:
        """At x=0 with h(0)=b: drift = (m-delta)*0 - (1-delta)*Q(b) = 0."""
        p = BASELINE_PARAMS
        x = np.array([0.0])
        h = np.array([p.b])
        mu = equilibrium_drift(x, h, p)
        assert mu[0] == pytest.approx(0.0, abs=1e-14)

    def test_drift_shape_matches_x(self) -> None:
        p = BASELINE_PARAMS
        x = np.linspace(0, 10, 50)
        h = fundamental_price(x, p)
        mu = equilibrium_drift(x, h, p)
        assert mu.shape == x.shape

    def test_drift_uses_generalized_inverse_of_h(self) -> None:
        """Verify formula: mu = (m-delta)*x - (1-delta)*Q(h)."""
        p = BASELINE_PARAMS
        x = np.array([1.0, 2.0, 3.0])
        h = np.array([0.15, 0.10, 0.05])
        expected = (p.m - p.delta) * x - (1.0 - p.delta) * generalized_inverse(h, p)
        np.testing.assert_allclose(equilibrium_drift(x, h, p), expected, atol=1e-14)


# ─── robin_exponent ─────────────────────────────────────────────────────────

class TestRobinExponent:
    def test_baseline_is_negative(self) -> None:
        """xi_- must be strictly negative for valid far-field decay."""
        xi = robin_exponent(BASELINE_PARAMS)
        assert xi < 0.0

    def test_satisfies_characteristic_equation(self) -> None:
        """0.5*sigma^2*xi*(xi-1) + (m-delta)*xi - r = 0."""
        p = BASELINE_PARAMS
        xi = robin_exponent(p)
        residual = 0.5 * p.sigma**2 * xi * (xi - 1) + (p.m - p.delta) * xi - p.r
        assert abs(residual) < 1e-12

    def test_baseline_approximate_value(self) -> None:
        """Numerically: xi_- ≈ -0.2638 for baseline params."""
        xi = robin_exponent(BASELINE_PARAMS)
        assert xi == pytest.approx(-0.2638, rel=0.01)

    def test_positive_r_gives_larger_magnitude(self) -> None:
        """Higher discounting should push xi_- more negative."""
        xi_low = robin_exponent(ModelParams(r=0.02))
        xi_high = robin_exponent(ModelParams(r=0.10))
        assert xi_high < xi_low  # more negative

    def test_various_params_satisfy_equation(self) -> None:
        for r in [0.02, 0.05, 0.10]:
            for sigma in [0.10, 0.25, 0.50]:
                p = ModelParams(r=r, sigma=sigma)
                xi = robin_exponent(p)
                res = 0.5 * sigma**2 * xi * (xi - 1) + (p.m - p.delta) * xi - r
                assert abs(res) < 1e-11


# ─── normalized_state ───────────────────────────────────────────────────────

class TestNormalizedState:
    def test_y_zero_at_x_zero(self) -> None:
        p = BASELINE_PARAMS
        assert normalized_state(np.array([0.0]), p)[0] == pytest.approx(0.0, abs=1e-14)

    def test_y_one_at_scale(self) -> None:
        """y = a*x/b = 1 when x = b/a."""
        p = BASELINE_PARAMS
        assert normalized_state(np.array([p.scale]), p)[0] == pytest.approx(1.0)

    def test_linear_in_x(self) -> None:
        p = BASELINE_PARAMS
        x = np.linspace(0, 20, 50)
        expected = p.a * x / p.b
        np.testing.assert_allclose(normalized_state(x, p), expected, atol=1e-14)
