"""
Economic primitives for the endogenous storage-option equilibrium model.

Custom implementation — Context7 found no library equivalent (paper Eq. 1-5).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Union

import numpy as np


@dataclass
class ModelParams:
    """Baseline economic parameters of the storable-commodity model."""
    a: float = 0.05       # Slope of inverse demand
    b: float = 0.20       # Intercept of inverse demand (choke price)
    r: float = 0.05       # Risk-free discount rate
    delta: float = 0.15   # Convenience/depreciation rate
    m: float = 0.0        # Drift (growth) rate of demand state
    sigma: float = 0.25   # Volatility of demand state diffusion

    def __post_init__(self) -> None:
        assert self.a > 0, "Slope a must be positive"
        assert self.b > 0, "Intercept b must be positive"
        assert self.r > 0, "Discount rate r must be positive"
        assert self.sigma > 0, "Volatility sigma must be positive"
        assert self.m <= self.r + self.delta, (
            "Existence condition m <= r + delta violated"
        )

    @property
    def scale(self) -> float:
        """Characteristic length scale b/a (fundamental support)."""
        return self.b / self.a


BASELINE_PARAMS = ModelParams()


def fundamental_price(x: np.ndarray, params: ModelParams) -> np.ndarray:
    """
    Compute the fundamental inverse-demand price P(x) = max(b - a*x, 0).

    Parameters
    ----------
    x : array of non-negative inventory levels
    params : ModelParams

    Returns
    -------
    P : array same shape as x, values in [0, b]
    """
    return np.maximum(params.b - params.a * x, 0.0)


def project_price(p: Union[float, np.ndarray], params: ModelParams) -> np.ndarray:
    """
    Project p onto [0, b]: Pi_{[0,b]}(p) = min(b, max(0, p)).

    Parameters
    ----------
    p : scalar or array
    params : ModelParams

    Returns
    -------
    projected value in [0, b]
    """
    return np.clip(p, 0.0, params.b)


def generalized_inverse(p: Union[float, np.ndarray], params: ModelParams) -> np.ndarray:
    """
    Generalized inverse Q(p) = (b - Pi_{[0,b]}(p)) / a.

    Maps price p to a quantity / inventory level.

    Parameters
    ----------
    p : scalar or array
    params : ModelParams

    Returns
    -------
    Q : non-negative array
    """
    return (params.b - project_price(p, params)) / params.a


def equilibrium_drift(x: np.ndarray, h: np.ndarray, params: ModelParams) -> np.ndarray:
    """
    Compute equilibrium drift mu_h(x) = (m - delta)*x - (1 - delta)*Q(h(x)).

    Parameters
    ----------
    x : grid nodes
    h : candidate price function evaluated at x
    params : ModelParams

    Returns
    -------
    mu : drift array, same shape as x
    """
    return ((params.m - params.delta) * x
            - (1.0 - params.delta) * generalized_inverse(h, params))


def robin_exponent(params: ModelParams) -> float:
    """
    Compute the negative characteristic root xi_- from the quadratic:
        0.5*sigma^2*xi*(xi-1) + (m-delta)*xi - r = 0
    equivalently:
        0.5*sigma^2*xi^2 + (m - delta - 0.5*sigma^2)*xi - r = 0

    The two roots are:
        xi = [-(m-delta-sigma^2/2) ± sqrt((m-delta-sigma^2/2)^2 + 2*r*sigma^2)] / sigma^2

    Returns the strictly negative root xi_-.

    Parameters
    ----------
    params : ModelParams

    Returns
    -------
    xi_minus : float < 0
    """
    sig2 = params.sigma ** 2
    b_coef = params.m - params.delta - sig2 / 2.0   # coefficient of xi in quadratic
    discriminant = b_coef ** 2 + 2.0 * params.r * sig2
    assert discriminant >= 0, "Discriminant negative — check parameters"
    xi_minus = (-b_coef - math.sqrt(discriminant)) / sig2
    assert xi_minus < 0, f"Expected negative root but got xi_- = {xi_minus}"
    return xi_minus


def normalized_state(x: np.ndarray, params: ModelParams) -> np.ndarray:
    """Normalized state y = a*x/b = x / (b/a)."""
    return params.a * x / params.b
