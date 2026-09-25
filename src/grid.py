"""
Grid generation and normalization for the storage-option equilibrium solver.

Custom implementation — Context7 found no library equivalent (paper §3.1).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.primitives import ModelParams, fundamental_price, normalized_state


@dataclass
class Grid:
    """Uniform spatial grid on [0, X_max]."""
    N: int          # Number of intervals (N+1 nodes)
    X_max: float    # Right boundary

    def __post_init__(self) -> None:
        assert self.N >= 2, "Need at least 2 intervals"
        assert self.X_max > 0, "X_max must be positive"

    @property
    def n_nodes(self) -> int:
        return self.N + 1

    @property
    def dx(self) -> float:
        return self.X_max / self.N

    @property
    def x(self) -> np.ndarray:
        return np.linspace(0.0, self.X_max, self.N + 1)


def make_baseline_grid(params: ModelParams, n_nodes: int = 1601) -> Grid:
    """
    Construct the baseline grid: X_max = 4*(b/a), n_nodes = 1601 → Delta_x = 0.01.

    Parameters
    ----------
    params : ModelParams
    n_nodes : int, default 1601

    Returns
    -------
    Grid
    """
    X_max = 4.0 * params.scale   # = 4*(b/a) = 16 under baseline params
    N = n_nodes - 1
    return Grid(N=N, X_max=X_max)


def fundamental_on_grid(grid: Grid, params: ModelParams) -> np.ndarray:
    """Evaluate P(x) = max(b-a*x, 0) on the grid."""
    return fundamental_price(grid.x, params)


def normalized_grid(grid: Grid, params: ModelParams) -> np.ndarray:
    """Compute normalized coordinates y_i = a*x_i/b."""
    return normalized_state(grid.x, params)
