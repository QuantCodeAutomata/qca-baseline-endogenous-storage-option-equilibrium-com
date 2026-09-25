"""
Tests for src/grid.py — Grid construction and normalization.

Validates: Grid dataclass, make_baseline_grid, fundamental_on_grid,
normalized_grid, and derived properties (dx, x, n_nodes).
"""
from __future__ import annotations

import numpy as np
import pytest

from src.grid import Grid, fundamental_on_grid, make_baseline_grid, normalized_grid
from src.primitives import BASELINE_PARAMS, ModelParams


# ─── Grid dataclass ─────────────────────────────────────────────────────────

class TestGrid:
    def test_n_nodes_property(self) -> None:
        g = Grid(N=100, X_max=10.0)
        assert g.n_nodes == 101

    def test_dx_property(self) -> None:
        g = Grid(N=200, X_max=4.0)
        assert g.dx == pytest.approx(4.0 / 200)

    def test_x_starts_at_zero(self) -> None:
        g = Grid(N=100, X_max=5.0)
        assert g.x[0] == pytest.approx(0.0)

    def test_x_ends_at_X_max(self) -> None:
        g = Grid(N=100, X_max=5.0)
        assert g.x[-1] == pytest.approx(5.0)

    def test_x_has_n_nodes_elements(self) -> None:
        g = Grid(N=100, X_max=5.0)
        assert len(g.x) == 101

    def test_x_is_uniform(self) -> None:
        g = Grid(N=200, X_max=10.0)
        diffs = np.diff(g.x)
        np.testing.assert_allclose(diffs, g.dx, rtol=1e-12)

    def test_small_n_minimum(self) -> None:
        g = Grid(N=2, X_max=1.0)
        assert g.n_nodes == 3

    def test_invalid_n_raises(self) -> None:
        with pytest.raises(AssertionError):
            Grid(N=1, X_max=1.0)

    def test_invalid_X_max_raises(self) -> None:
        with pytest.raises(AssertionError):
            Grid(N=10, X_max=0.0)


# ─── make_baseline_grid ──────────────────────────────────────────────────────

class TestMakeBaselineGrid:
    def test_default_x_max(self) -> None:
        """X_max = 4*(b/a) = 4*4 = 16 under baseline params."""
        g = make_baseline_grid(BASELINE_PARAMS, n_nodes=1601)
        assert g.X_max == pytest.approx(16.0)

    def test_default_n_nodes(self) -> None:
        g = make_baseline_grid(BASELINE_PARAMS, n_nodes=1601)
        assert g.n_nodes == 1601

    def test_default_dx(self) -> None:
        """Delta_x = 16/1600 = 0.01 under baseline params and n_nodes=1601."""
        g = make_baseline_grid(BASELINE_PARAMS, n_nodes=1601)
        assert g.dx == pytest.approx(0.01, rel=1e-12)

    def test_coarse_grid_n201(self) -> None:
        g = make_baseline_grid(BASELINE_PARAMS, n_nodes=201)
        assert g.n_nodes == 201
        assert g.dx == pytest.approx(16.0 / 200)

    def test_custom_params_rescales_domain(self) -> None:
        """For different (a, b) with same b/a, X_max should match 4*(b/a)."""
        p = ModelParams(a=0.10, b=0.40, r=0.05, delta=0.15, m=0, sigma=0.25)
        g = make_baseline_grid(p, n_nodes=401)
        assert g.X_max == pytest.approx(4.0 * p.scale)

    def test_x_min_is_zero_x_max_correct(self) -> None:
        g = make_baseline_grid(BASELINE_PARAMS, n_nodes=801)
        assert g.x[0] == pytest.approx(0.0)
        assert g.x[-1] == pytest.approx(16.0)


# ─── fundamental_on_grid ────────────────────────────────────────────────────

class TestFundamentalOnGrid:
    def test_at_left_boundary(self) -> None:
        """P(0) = b."""
        g = make_baseline_grid(BASELINE_PARAMS, n_nodes=101)
        P = fundamental_on_grid(g, BASELINE_PARAMS)
        assert P[0] == pytest.approx(BASELINE_PARAMS.b)

    def test_non_negative(self) -> None:
        g = make_baseline_grid(BASELINE_PARAMS, n_nodes=201)
        P = fundamental_on_grid(g, BASELINE_PARAMS)
        assert np.all(P >= 0.0)

    def test_zero_at_and_beyond_scale(self) -> None:
        """P(x) = 0 for x >= b/a."""
        g = make_baseline_grid(BASELINE_PARAMS, n_nodes=1601)
        P = fundamental_on_grid(g, BASELINE_PARAMS)
        scale_idx = int(BASELINE_PARAMS.scale / g.dx)
        assert np.all(P[scale_idx:] == pytest.approx(0.0, abs=1e-13))

    def test_length_matches_n_nodes(self) -> None:
        g = make_baseline_grid(BASELINE_PARAMS, n_nodes=401)
        P = fundamental_on_grid(g, BASELINE_PARAMS)
        assert len(P) == g.n_nodes


# ─── normalized_grid ────────────────────────────────────────────────────────

class TestNormalizedGrid:
    def test_starts_at_zero(self) -> None:
        g = make_baseline_grid(BASELINE_PARAMS, n_nodes=101)
        y = normalized_grid(g, BASELINE_PARAMS)
        assert y[0] == pytest.approx(0.0)

    def test_ends_at_four(self) -> None:
        """X_max = 4*(b/a) so y[-1] = a*X_max/b = 4."""
        g = make_baseline_grid(BASELINE_PARAMS, n_nodes=1601)
        y = normalized_grid(g, BASELINE_PARAMS)
        assert y[-1] == pytest.approx(4.0, rel=1e-10)

    def test_one_at_scale_node(self) -> None:
        """y = 1 at x = b/a = 4; this corresponds to index 400 when dx=0.01."""
        g = make_baseline_grid(BASELINE_PARAMS, n_nodes=1601)
        y = normalized_grid(g, BASELINE_PARAMS)
        idx = int(BASELINE_PARAMS.scale / g.dx)
        assert y[idx] == pytest.approx(1.0, rel=1e-10)

    def test_proportional_to_x(self) -> None:
        g = make_baseline_grid(BASELINE_PARAMS, n_nodes=201)
        y = normalized_grid(g, BASELINE_PARAMS)
        expected = BASELINE_PARAMS.a * g.x / BASELINE_PARAMS.b
        np.testing.assert_allclose(y, expected, atol=1e-14)
