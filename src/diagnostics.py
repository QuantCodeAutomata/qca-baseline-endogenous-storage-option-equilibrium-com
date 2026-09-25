"""
Diagnostics for validating the computed equilibrium solution.

Checks admissibility (P <= f <= b, f(0)=b, monotonicity, Lipschitz),
complementarity, and convergence properties.

Custom implementation — Context7 found no library equivalent.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.fixed_point import EquilibriumResult
from src.operator import fd_residual
from src.primitives import ModelParams, equilibrium_drift


@dataclass
class DiagnosticsResult:
    """Summary of all validation checks."""
    # Admissibility
    f_geq_P: bool
    f_leq_b: bool
    f0_eq_b: bool
    f_nonincreasing: bool
    lipschitz_ok: bool
    estimated_lipschitz: float
    a_param: float              # inverse-demand slope (for Lipschitz bound display)
    # Complementarity at interior nodes
    complementarity_max_violation: float
    complementarity_ok: bool
    # Outer residual
    outer_tol_met: bool
    final_residual: float
    # Overall
    all_ok: bool

    def report(self) -> str:
        lines = [
            "=== Equilibrium Diagnostics ===",
            f"  f >= P everywhere:        {self.f_geq_P}",
            f"  f <= b everywhere:        {self.f_leq_b}",
            f"  f(0) = b:                 {self.f0_eq_b}",
            f"  f non-increasing:         {self.f_nonincreasing}",
            f"  Lipschitz bound ok:       {self.lipschitz_ok} "
            f"(est. Lip={self.estimated_lipschitz:.6f}, a={self.a_param:.4f})",
            f"  Complementarity ok:       {self.complementarity_ok} "
            f"(max viol={self.complementarity_max_violation:.2e})",
            f"  Outer residual < tol:     {self.outer_tol_met} "
            f"(residual={self.final_residual:.2e})",
            f"  ALL CHECKS PASS:          {self.all_ok}",
        ]
        return "\n".join(lines)


def run_diagnostics(
    result: EquilibriumResult,
    tol: float = 1e-8,
    lipschitz_tol: float = 0.1,
) -> DiagnosticsResult:
    """
    Run all admissibility and complementarity checks on the equilibrium solution.

    Parameters
    ----------
    result : EquilibriumResult
    tol : numerical tolerance for equality checks
    lipschitz_tol : allowed excess above a for Lipschitz constant

    Returns
    -------
    DiagnosticsResult
    """
    params = result.params
    grid = result.grid
    f = result.f
    P = result.P
    a = params.a
    dx = grid.dx
    N = grid.N

    # 1. f >= P everywhere
    f_geq_P = bool(np.all(f >= P - tol))

    # 2. f <= b everywhere
    f_leq_b = bool(np.all(f <= params.b + tol))

    # 3. f(0) = b
    f0_eq_b = bool(abs(f[0] - params.b) < tol)

    # 4. f non-increasing (discrete: f_{i+1} <= f_i + tol)
    diffs = np.diff(f)
    f_nonincreasing = bool(np.all(diffs <= tol))

    # 5. Discrete Lipschitz: |f_i - f_{i+1}| / dx <= a + lipschitz_tol
    lip_estimates = np.abs(diffs) / dx
    est_lip = float(np.max(lip_estimates))
    lipschitz_ok = est_lip <= a + lipschitz_tol

    # 6. Complementarity: min(V-P, rV - A_h V) ≈ 0 at interior nodes
    mu = equilibrium_drift(grid.x, f, params)
    pde_res = fd_residual(grid, params, mu, f)  # r*V_i - A_h V_i, length N-1
    obstacle_res = f[1:N] - P[1:N]              # V_i - P_i, length N-1

    # At each interior node: min(obstacle_res, pde_res) should be ~ 0
    comp_violations = np.minimum(np.abs(obstacle_res), np.abs(pde_res))
    # The actual complementarity condition: for stopping nodes, pde_res >= 0
    # for continuation, obstacle_res >= 0. Violation = both negative.
    comp_max = float(np.max(comp_violations))
    complementarity_ok = comp_max < 1e-6

    # 7. Outer residual
    final_res = result.residuals[-1] if result.residuals else float("inf")
    outer_tol_met = final_res < result.tol_outer

    all_ok = (f_geq_P and f_leq_b and f0_eq_b and f_nonincreasing
              and lipschitz_ok and complementarity_ok and outer_tol_met)

    return DiagnosticsResult(
        f_geq_P=f_geq_P,
        f_leq_b=f_leq_b,
        f0_eq_b=f0_eq_b,
        f_nonincreasing=f_nonincreasing,
        lipschitz_ok=lipschitz_ok,
        estimated_lipschitz=est_lip,
        a_param=float(a),
        complementarity_max_violation=comp_max,
        complementarity_ok=complementarity_ok,
        outer_tol_met=outer_tol_met,
        final_residual=final_res,
        all_ok=all_ok,
    )
