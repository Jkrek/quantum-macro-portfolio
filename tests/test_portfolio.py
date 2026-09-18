import numpy as np
import pandas as pd
import pytest

from qmp.data.market_data import compute_returns
from qmp.evaluation import metrics
from qmp.optimization import markowitz


def test_compute_returns():
    prices = pd.DataFrame({"A": [100.0, 110.0, 99.0]})
    np.testing.assert_allclose(compute_returns(prices)["A"], [0.10, -0.10])


def test_max_drawdown():
    returns = pd.Series([0.10, -0.50, 0.20])
    assert metrics.max_drawdown(returns) == pytest.approx(-0.50)


def test_annualized_return_is_geometric():
    returns = pd.Series([0.01] * 252)
    assert metrics.annualized_return(returns) == pytest.approx(1.01**252 - 1)


def test_min_variance_two_uncorrelated_assets():
    # Analytic: w_1 = s2^2 / (s1^2 + s2^2)
    sigma = pd.DataFrame(np.diag([0.04, 0.01]), index=["A", "B"], columns=["A", "B"])
    w = markowitz.min_variance(sigma)
    assert w["A"] == pytest.approx(0.2, abs=1e-6)
    assert w["B"] == pytest.approx(0.8, abs=1e-6)


def test_mean_variance_weights_valid_and_risk_sensitive():
    mu = pd.Series([0.12, 0.05, 0.08], index=list("ABC"))
    sigma = pd.DataFrame([[0.06, 0.00, 0.01],
                          [0.00, 0.01, 0.00],
                          [0.01, 0.00, 0.03]], index=mu.index, columns=mu.index)
    aggressive = markowitz.mean_variance(mu, sigma, risk_aversion=0.1)
    cautious = markowitz.mean_variance(mu, sigma, risk_aversion=20.0)
    for w in (aggressive, cautious):
        assert w.sum() == pytest.approx(1.0)
        assert (w >= -1e-9).all()
    assert markowitz.portfolio_volatility(cautious, sigma) < markowitz.portfolio_volatility(aggressive, sigma)


def test_max_sharpe_beats_equal_weight():
    mu = np.array([0.10, 0.04, 0.07])
    sigma = np.array([[0.04, 0.0, 0.0], [0.0, 0.005, 0.0], [0.0, 0.0, 0.02]])
    sharpe = lambda w: markowitz.portfolio_return(w, mu) / markowitz.portfolio_volatility(w, sigma)
    assert sharpe(markowitz.max_sharpe(mu, sigma)) >= sharpe(np.full(3, 1 / 3))
