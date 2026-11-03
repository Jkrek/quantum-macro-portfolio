"""Look-ahead bias is invisible in results but fatal to them, so it is tested
directly here on synthetic data (no network access required).
"""

import numpy as np
import pandas as pd
import pytest

from qmp.data.macro_data import FRED_SERIES, as_of, available_at, release_lags
from qmp.features.features import (
    assemble_features,
    macro_features,
    market_features,
    standardize,
)


@pytest.fixture
def macro():
    months = pd.date_range("2020-01-01", periods=24, freq="MS")
    days = pd.date_range("2020-01-01", periods=730, freq="D")
    return pd.concat([
        pd.Series(np.arange(24, dtype=float) + 100, index=months, name="cpi"),
        pd.Series(np.arange(24, dtype=float) / 10 + 4, index=months, name="unemployment"),
        pd.Series(np.linspace(2.0, 4.0, 730), index=days, name="treasury_10y"),
        pd.Series(np.linspace(1.0, 3.5, 730), index=days, name="treasury_2y"),
    ], axis=1, sort=False)


def test_every_series_has_a_release_lag():
    assert all(spec.release_lag_days >= 0 for spec in FRED_SERIES.values())
    # Monthly survey data cannot be known faster than daily market data.
    assert FRED_SERIES["cpi"].release_lag_days > FRED_SERIES["treasury_10y"].release_lag_days
    assert FRED_SERIES["gdp"].release_lag_days >= 90


def test_available_at_shifts_by_each_series_lag(macro):
    shifted = available_at(macro)
    lags = release_lags(macro.columns)
    first_cpi = macro["cpi"].dropna().index[0]
    assert shifted["cpi"].dropna().index[0] == first_cpi + pd.Timedelta(days=int(lags["cpi"]))
    first_yield = macro["treasury_10y"].dropna().index[0]
    assert shifted["treasury_10y"].dropna().index[0] == first_yield + pd.Timedelta(days=1)


def test_as_of_never_returns_unpublished_data(macro):
    """The core guarantee: the value used on date d was published on or before d."""
    shifted = available_at(macro)
    query = pd.date_range("2020-03-01", "2021-12-01", freq="ME")
    snapshot = as_of(shifted, query)

    for date in query:
        for column in macro.columns:
            value = snapshot.loc[date, column]
            if pd.isna(value):
                continue
            released = shifted[column].dropna()
            published_by_now = released[released.index <= date]
            assert value == pytest.approx(published_by_now.iloc[-1])
            # And the value is genuinely stale relative to the raw series.
            assert not np.isclose(value, macro[column].dropna().iloc[-1]) or date == query[-1]


def test_as_of_is_empty_before_first_release(macro):
    early = as_of(available_at(macro), pd.DatetimeIndex(["2020-01-05"]))
    # January CPI is published in mid-February, so it cannot be read on Jan 5...
    assert early["cpi"].isna().all()
    assert early["unemployment"].isna().all()
    # ...but a market yield with a one-day lag is already available.
    assert early["treasury_10y"].notna().all()
    assert as_of(available_at(macro), pd.DatetimeIndex(["2020-01-01"]))["treasury_10y"].isna().all()


def test_macro_features_derive_curve_and_changes(macro):
    features = macro_features(macro)
    assert features["yield_curve"].iloc[-1] == pytest.approx(
        macro["treasury_10y"].iloc[-1] - macro["treasury_2y"].iloc[-1])
    assert "inflation_yoy" in features and "unemployment_change_12m" in features


def test_macro_features_tolerate_missing_series(macro):
    features = macro_features(macro[["treasury_10y"]])
    assert "treasury_10y" in features
    assert "yield_curve" not in features   # needs the 2-year leg


def test_market_features_are_backward_looking():
    prices = pd.DataFrame(
        {"SPY": np.linspace(100, 200, 600), "TLT": np.linspace(100, 90, 600)},
        index=pd.bdate_range("2020-01-01", periods=600))
    features = market_features(prices)
    assert {"SPY_momentum_3m", "TLT_volatility_3m", "SPY_drawdown"} <= set(features.columns)
    # A 3-month window cannot produce a value in the first 3 months.
    assert features["SPY_momentum_3m"].iloc[:62].isna().all()
    assert features["SPY_drawdown"].max() <= 1e-12       # monotonically rising price
    assert features["TLT_drawdown"].iloc[-1] < 0


def test_assemble_features_aligns_to_trading_days(macro):
    prices = pd.DataFrame({"SPY": np.linspace(100, 200, 500)},
                          index=pd.bdate_range("2020-01-01", periods=500))
    features = assemble_features(available_at(macro), prices)
    assert features.index.equals(prices.index)
    assert "yield_curve" in features and "SPY_momentum_3m" in features


def test_standardize_uses_only_past_observations():
    values = pd.DataFrame({"x": np.arange(1000.0)},
                          index=pd.bdate_range("2015-01-01", periods=1000))
    z = standardize(values, window=252, min_periods=100)
    assert z["x"].iloc[:99].isna().all()
    # A steadily rising series is always above its own trailing mean.
    assert (z["x"].dropna() > 0).all()


def test_change_over_is_calendar_correct_on_irregular_index():
    """A 12-month change must mean 12 months even when rows are irregular."""
    from qmp.features.features import change_over
    rng = np.random.default_rng(0)
    days = pd.date_range("2018-01-01", "2021-12-31", freq="D")
    irregular = days[np.sort(rng.choice(len(days), size=900, replace=False))]
    # A series that rises by exactly 1 per calendar day:
    level = pd.Series((irregular - irregular[0]).days.astype(float), index=irregular)
    yoy = change_over(level, 12).dropna()
    # Exactly 365/366 when an observation exists 12 months back; otherwise the
    # last value *before* that date is used, which can only add the gap length.
    max_gap = int(pd.Series(irregular).diff().max().days)
    assert yoy.min() >= 365
    assert yoy.max() <= 366 + max_gap
    assert (yoy.isin([365.0, 366.0])).mean() > 0.6


def test_monthly_macro_features_sample_month_ends(macro):
    from qmp.features.features import monthly_macro_features
    monthly = monthly_macro_features(available_at(macro))
    assert (monthly.index == monthly.index.to_period("M").to_timestamp("M")).all()
    assert monthly["inflation_yoy"].dropna().iloc[-1] == pytest.approx(
        (122 / 110 - 1) * 100, rel=0.02)  # synthetic CPI rises 1 point per month
