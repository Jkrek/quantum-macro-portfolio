"""Feature engineering: turn raw macro series and prices into a state vector X_t.

Macro features describe the economy (level and direction); market features
describe each asset's own behaviour. Both are built so that the value carried
at date t was knowable at date t:

  * macro series are shifted by their publication lag before anything is
    computed (see qmp.data.macro_data.available_at),
  * every rolling window looks backwards only,
  * `assemble_features` forward-fills from released observations onto the
    trading calendar, never interpolating between a past and a future point.
"""

import numpy as np
import pandas as pd

from qmp.config import TRADING_DAYS


def macro_features(macro: pd.DataFrame) -> pd.DataFrame:
    """Derived macro variables: levels, slopes and rates of change.

    Levels alone are weak regime signals -- 5% unemployment falling and 5%
    rising are opposite economic states -- so each level is paired with its
    change.
    """
    features = pd.DataFrame(index=macro.index)
    have = set(macro.columns)

    if {"treasury_10y", "treasury_2y"} <= have:
        features["yield_curve"] = macro["treasury_10y"] - macro["treasury_2y"]
    if "treasury_10y" in have:
        features["treasury_10y"] = macro["treasury_10y"]
        features["treasury_10y_change_3m"] = macro["treasury_10y"].ffill().diff(63)
    if "cpi" in have:
        inflation = macro["cpi"].ffill()
        features["inflation_yoy"] = inflation.pct_change(252) * 100
        features["inflation_change_6m"] = features["inflation_yoy"].diff(126)
    if "core_cpi" in have:
        features["core_inflation_yoy"] = macro["core_cpi"].ffill().pct_change(252) * 100
    if "fed_funds" in have:
        features["fed_funds"] = macro["fed_funds"].ffill()
        features["fed_funds_change_12m"] = features["fed_funds"].diff(252)
        if "inflation_yoy" in features:
            # Negative real policy rate = stimulative, positive = restrictive.
            features["real_fed_funds"] = features["fed_funds"] - features["inflation_yoy"]
    if "unemployment" in have:
        features["unemployment"] = macro["unemployment"].ffill()
        features["unemployment_change_12m"] = features["unemployment"].diff(252)
    if "industrial_production" in have:
        features["industrial_production_yoy"] = macro["industrial_production"].ffill().pct_change(252) * 100
    if "gdp" in have:
        features["gdp_growth_yoy"] = macro["gdp"].ffill().pct_change(252) * 100
    if "sentiment" in have:
        features["sentiment"] = macro["sentiment"].ffill()
        features["sentiment_change_6m"] = features["sentiment"].diff(126)
    if "credit_spread" in have:
        features["credit_spread"] = macro["credit_spread"].ffill()
        features["credit_spread_change_3m"] = features["credit_spread"].diff(63)
    if "vix" in have:
        features["vix"] = macro["vix"].ffill()

    return features


def market_features(prices: pd.DataFrame, returns: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-asset momentum, volatility and drawdown, flattened to ASSET_feature columns."""
    returns = prices.pct_change().dropna() if returns is None else returns
    wealth = (1 + returns).cumprod()
    frames = {
        "momentum_12_1": prices.pct_change(252).shift(21),   # 12-month return skipping the last month
        "momentum_3m": prices.pct_change(63),
        "volatility_3m": returns.rolling(63).std() * np.sqrt(TRADING_DAYS),
        "volatility_12m": returns.rolling(252).std() * np.sqrt(TRADING_DAYS),
        "drawdown": wealth / wealth.cummax() - 1,
    }
    out = pd.concat(
        {name: frame for name, frame in frames.items()}, axis=1).sort_index()
    out.columns = [f"{asset}_{name}" for name, asset in out.columns]
    return out.sort_index(axis=1)


def assemble_features(macro_available: pd.DataFrame, prices: pd.DataFrame,
                      dates=None) -> pd.DataFrame:
    """Join released macro features and market features on the trading calendar.

    `macro_available` must already be indexed by release date
    (qmp.data.macro_data.available_at), otherwise this reintroduces look-ahead.
    """
    dates = prices.index if dates is None else pd.DatetimeIndex(dates)
    macro = macro_features(macro_available).sort_index().ffill().reindex(dates, method="ffill")
    market = market_features(prices).reindex(dates)
    return pd.concat([macro, market], axis=1)


def standardize(features: pd.DataFrame, window: int = 252 * 5,
                min_periods: int = 252) -> pd.DataFrame:
    """Expanding/rolling z-score using only past observations.

    Standardizing over the whole sample would leak the future distribution into
    every historical point, which is a subtle but real form of look-ahead.
    """
    mean = features.rolling(window, min_periods=min_periods).mean()
    std = features.rolling(window, min_periods=min_periods).std()
    return ((features - mean) / std.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
