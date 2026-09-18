"""Performance and risk metrics for return series.

Every function accepts a Series (one asset/portfolio) or a DataFrame
(one column per asset) of periodic simple returns.
"""

import numpy as np
import pandas as pd

from qmp.config import TRADING_DAYS


def annualized_return(returns, periods: int = TRADING_DAYS):
    """Geometric (compound) annual growth rate."""
    growth = (1 + returns).prod()
    return growth ** (periods / len(returns)) - 1


def annualized_volatility(returns, periods: int = TRADING_DAYS):
    return returns.std() * np.sqrt(periods)


def sharpe_ratio(returns, risk_free: float = 0.0, periods: int = TRADING_DAYS):
    """Annualized Sharpe ratio; `risk_free` is an annual rate."""
    excess = returns - risk_free / periods
    return excess.mean() / excess.std() * np.sqrt(periods)


def sortino_ratio(returns, risk_free: float = 0.0, periods: int = TRADING_DAYS):
    excess = returns - risk_free / periods
    downside = np.sqrt((np.minimum(excess, 0) ** 2).mean())
    return excess.mean() / downside * np.sqrt(periods)


def drawdown(returns):
    """Percentage decline from the running peak of cumulative wealth."""
    wealth = (1 + returns).cumprod()
    return wealth / wealth.cummax() - 1


def max_drawdown(returns):
    return drawdown(returns).min()


def calmar_ratio(returns, periods: int = TRADING_DAYS):
    return annualized_return(returns, periods) / abs(max_drawdown(returns))


def rolling_return(returns, window: int = 63):
    """Compound return over a trailing window (63 trading days ~ one quarter)."""
    return (1 + returns).rolling(window).apply(np.prod, raw=True) - 1


def rolling_volatility(returns, window: int = 63, periods: int = TRADING_DAYS):
    return returns.rolling(window).std() * np.sqrt(periods)


def summary_table(returns: pd.DataFrame, risk_free: float = 0.0,
                  periods: int = TRADING_DAYS) -> pd.DataFrame:
    """One row per asset with the headline risk/return statistics."""
    return pd.DataFrame({
        "ann_return": annualized_return(returns, periods),
        "ann_volatility": annualized_volatility(returns, periods),
        "sharpe": sharpe_ratio(returns, risk_free, periods),
        "sortino": sortino_ratio(returns, risk_free, periods),
        "max_drawdown": max_drawdown(returns),
        "calmar": calmar_ratio(returns, periods),
    })
