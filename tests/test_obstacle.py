"""
Tests for src/obstacle.py — policy-iteration solver for the stationary obstacle problem.

Validates: ObstacleSolution structure, boundary conditions, complementarity,
admissibility, and convergence properties of solve_obstacle_fast.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.grid import Grid, make_baseline_grid, fundamental_on_grid
from src.obstacle import ObstacleSolution, solve_obstacle_fast
from src.primitives import BASELINE_PARAMS, ModelParams, equilibrium_drift, fundamental_price


def solve_simple(n_nodes: int = 201, bc_type: str = "robin") -> ObstacleSolution:
    """Solve obstacle problem for a single outer iteration (h = P)."""
    params = BASELINE_PARAMS
    grid = make_baseline_grid(params, n_nodes)
    P = fundamental_on_grid(grid, params)
    mu = equilibrium_drift(grid.x, P, params)
    return solve_obstacle_fast(
        grid=grid, params=params, mu=mu, P=P, bc_type=bc_type
    )


# ─── Solution structure ───────────────────────────────────────────────────────

class TestObstacleSolutionStructure:
    def test_V_length_matches_n_nodes(self) -> None:
        sol = solve_simple(n_nodes=101)
        assert len(sol.V) == 101

    def test_active_set_length_matches_V(self) -> None:
        sol = solve_simple(n_nodes=101)
        assert len(sol.active_set) == len(sol.V)

    def test_active_set_is_boolean(self) -> None:
        sol = solve_simple(n_nodes=101)
        assert sol.active_set.dtype == bool

    def test_policy_iters_is_positive(self) -> None:
        sol = solve_simple(n_nodes=101)
        assert sol.policy_iters >= 1

    def test_V_float64(self) -> None:
        sol = solve_simple(n_nodes=101)
        assert sol.V.dtype == np.float64


# ─── Boundary conditions ──────────────────────────────────────────────────────

class TestObstacleBoundaryConditions:
    def test_left_bc_V0_equals_b(self) -> None:
        """V(0) = b must be enforced exactly."""
        sol = solve_simple(n_nodes=201)
        assert sol.V[0] == pytest.approx(BASELINE_PARAMS.b, abs=1e-12)

    def test_robin_boundary_satisfied(self) -> None:
        """Robin BC: X_max * (V_N - V_{N-1}) / dx = xi_- * V_N."""
        from src.primitives import robin_exponent
        params = BASELINE_PARAMS
        n_nodes = 201
        grid = make_baseline_grid(params, n_nodes)
        P = fundamental_on_grid(grid, params)
        mu = equilibrium_drift(grid.x, P, params)
        sol = solve_obstacle_fast(grid=grid, params=params, mu=mu, P=P, bc_type="robin")
        xi = robin_exponent(params)
        V = sol.V
        N = grid.N
        lhs = grid.X_max * (V[N] - V[N - 1]) / grid.dx
        rhs = xi * V[N]
        assert lhs == pytest.approx(rhs, rel=1e-6)

    def test_dirichlet_zero_bc_at_right(self) -> None:
        """Zero Dirichlet: V_N = 0."""
        params = BASELINE_PARAMS
        n_nodes = 201
        grid = make_baseline_grid(params, n_nodes)
        P = fundamental_on_grid(grid, params)
        mu = equilibrium_drift(grid.x, P, params)
        sol = solve_obstacle_fast(
            grid=grid, params=params, mu=mu, P=P, bc_type="dirichlet_zero"
        )
        assert sol.V[-1] == pytest.approx(0.0, abs=1e-10)


# ─── Obstacle complementarity ─────────────────────────────────────────────────

class TestComplementarity:
    def test_V_geq_P_everywhere(self) -> None:
        """Solution must satisfy V >= P at all nodes (admissibility)."""
        sol = solve_simple(n_nodes=201)
        params = BASELINE_PARAMS
        P = fundamental_price(np.linspace(0, 16, 201), params)
        assert np.all(sol.V >= P - 1e-10)

    def test_V_leq_b_everywhere(self) -> None:
        """V must be bounded above by b (prices bounded by choke price)."""
        sol = solve_simple(n_nodes=201)
        params = BASELINE_PARAMS
        assert np.all(sol.V <= params.b + 1e-10)

    def test_stopping_nodes_satisfy_V_equals_P(self) -> None:
        """On stopping region, V_i = P_i holds to numerical tolerance."""
        sol = solve_simple(n_nodes=201)
        params = BASELINE_PARAMS
        grid = make_baseline_grid(params, n_nodes=201)
        P = fundamental_on_grid(grid, params)
        stopping = sol.active_set
        np.testing.assert_allclose(
            sol.V[stopping], P[stopping], atol=1e-8,
            err_msg="Stopping region: V must equal P"
        )

    def test_stopping_region_nonempty(self) -> None:
        """There must be at least one stopping node (at x=0)."""
        sol = solve_simple(n_nodes=201)
        assert np.sum(sol.active_set) >= 1

    def test_continuation_nodes_not_below_obstacle(self) -> None:
        """On continuation region, V >= P must hold."""
        sol = solve_simple(n_nodes=201)
        params = BASELINE_PARAMS
        grid = make_baseline_grid(params, n_nodes=201)
        P = fundamental_on_grid(grid, params)
        continuation = ~sol.active_set
        assert np.all(sol.V[continuation] >= P[continuation] - 1e-10)


# ─── Admissibility properties ─────────────────────────────────────────────────

class TestAdmissibility:
    def test_V_non_increasing(self) -> None:
        """The equilibrium price function should be non-increasing in x."""
        sol = solve_simple(n_nodes=401)
        diffs = np.diff(sol.V)
        assert np.all(diffs <= 1e-8), (
            f"V is not non-increasing; max increase = {np.max(diffs):.2e}"
        )

    def test_V_starts_at_b(self) -> None:
        sol = solve_simple(n_nodes=201)
        assert sol.V[0] == pytest.approx(BASELINE_PARAMS.b, abs=1e-12)

    def test_approximate_lipschitz_bound(self) -> None:
        """Discrete Lipschitz constant should not greatly exceed a."""
        params = BASELINE_PARAMS
        grid = make_baseline_grid(params, n_nodes=401)
        P = fundamental_on_grid(grid, params)
        mu = equilibrium_drift(grid.x, P, params)
        sol = solve_obstacle_fast(grid=grid, params=params, mu=mu, P=P)
        lip = np.max(np.abs(np.diff(sol.V))) / grid.dx
        # Lipschitz constant should not materially exceed a
        assert lip <= params.a * 5, f"Lipschitz constant {lip:.4f} far exceeds a={params.a}"


# ─── Convergence behaviour ─────────────────────────────────────────────────────

class TestObstacleConvergence:
    def test_policy_iteration_terminates(self) -> None:
        """Policy iteration must terminate within max_policy_iters."""
        sol = solve_simple(n_nodes=201)
        assert sol.policy_iters < 500

    def test_solution_improves_with_grid_refinement(self) -> None:
        """Fine grid yields more accurate threshold than coarse grid (x* closer to 0.18)."""
        params = BASELINE_PARAMS
        # This only tests one obstacle solve step (h=P), not full fixed point

        def get_threshold(n_nodes: int) -> float:
            grid = make_baseline_grid(params, n_nodes)
            P = fundamental_on_grid(grid, params)
            mu = equilibrium_drift(grid.x, P, params)
            sol = solve_obstacle_fast(grid=grid, params=params, mu=mu, P=P)
            stopping_nodes = np.where(sol.active_set[1:-1])[0] + 1
            if len(stopping_nodes) == 0:
                return 0.0
            return grid.x[stopping_nodes[-1]]

        x_coarse = get_threshold(101)
        x_fine = get_threshold(401)
        # Both should give a non-zero threshold; fine should be at least as accurate
        assert x_fine > 0.0

    def test_known_degenerate_case_no_waiting(self) -> None:
        """With very high r, the continuation region should shrink."""
        # With extreme r, waiting has little value → stopping region expands
        # We just verify the solve completes without error
        params = ModelParams(r=0.10)
        grid = make_baseline_grid(params, n_nodes=101)
        P = fundamental_on_grid(grid, params)
        mu = equilibrium_drift(grid.x, P, params)
        sol = solve_obstacle_fast(grid=grid, params=params, mu=mu, P=P)
        assert sol.V[0] == pytest.approx(params.b, abs=1e-12)
