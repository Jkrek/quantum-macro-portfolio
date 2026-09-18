"""Continuous mean-variance (Markowitz) portfolio optimization.

Weights w sum to 1. With long_only=True they are also constrained to [0, 1].
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from qmp.config import TRADING_DAYS


def expected_returns(returns: pd.DataFrame, periods: int = TRADING_DAYS) -> pd.Series:
    """Historical-mean estimate of annualized expected returns (mu)."""
    return returns.mean() * periods


def covariance_matrix(returns: pd.DataFrame, periods: int = TRADING_DAYS) -> pd.DataFrame:
    """Sample covariance of returns, annualized (Sigma)."""
    return returns.cov() * periods


def portfolio_return(w, mu) -> float:
    return float(np.asarray(w) @ np.asarray(mu))


def portfolio_volatility(w, sigma) -> float:
    w = np.asarray(w)
    return float(np.sqrt(w @ np.asarray(sigma) @ w))


def _optimize(objective, n: int, long_only: bool, extra_constraints=(), labels=None) -> pd.Series:
    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}, *extra_constraints]
    bounds = [(0.0, 1.0)] * n if long_only else None
    result = minimize(objective, np.full(n, 1.0 / n), method="SLSQP",
                      bounds=bounds, constraints=constraints,
                      options={"ftol": 1e-12, "maxiter": 1000})
    if not result.success:
        raise RuntimeError(f"Portfolio optimization failed: {result.message}")
    return pd.Series(result.x, index=labels)


def _labels(mu_or_sigma):
    return getattr(mu_or_sigma, "index", None)


def mean_variance(mu, sigma, risk_aversion: float = 1.0, long_only: bool = True) -> pd.Series:
    """Solve max_w [ mu^T w - lambda * w^T Sigma w ]."""
    m, s = np.asarray(mu), np.asarray(sigma)
    return _optimize(lambda w: -(w @ m) + risk_aversion * (w @ s @ w),
                     len(m), long_only, labels=_labels(mu))


def min_variance(sigma, long_only: bool = True) -> pd.Series:
    s = np.asarray(sigma)
    return _optimize(lambda w: w @ s @ w, len(s), long_only, labels=_labels(sigma))


def max_sharpe(mu, sigma, risk_free: float = 0.0, long_only: bool = True) -> pd.Series:
    m, s = np.asarray(mu), np.asarray(sigma)
    return _optimize(lambda w: -(w @ m - risk_free) / np.sqrt(w @ s @ w),
                     len(m), long_only, labels=_labels(mu))


def efficient_frontier(mu, sigma, n_points: int = 50, long_only: bool = True) -> pd.DataFrame:
    """Minimum-variance portfolio for each target return between the
    min-variance portfolio's return and the highest single-asset return."""
    m, s = np.asarray(mu), np.asarray(sigma)
    labels = _labels(mu)
    r_lo = portfolio_return(min_variance(s, long_only), m)
    rows = []
    for target in np.linspace(r_lo, m.max(), n_points):
        target_constraint = {"type": "eq", "fun": lambda w, t=target: w @ m - t}
        w = _optimize(lambda w: w @ s @ w, len(m), long_only, [target_constraint], labels)
        rows.append({"return": target, "volatility": portfolio_volatility(w, s), **w.to_dict()})
    return pd.DataFrame(rows)
