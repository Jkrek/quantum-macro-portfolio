"""Macroeconomic series from FRED, with publication lags attached.

FRED's public CSV endpoint needs no API key. Each observation is stamped with
the *start of the period it describes*, not the date it was published: August
CPI carries the timestamp 2026-08-01 but is not known to anyone until
mid-September. Using the raw index in a backtest is therefore look-ahead bias,
and it is the single easiest way to build a strategy that cannot be traded.

Every series here carries a `release_lag_days` estimate, and `available_at`
re-indexes a frame by when each number could first have been read.

Limitation: FRED serves the *current, revised* value of each observation. GDP
and payrolls are revised substantially after first release, so a fully honest
backtest needs the real-time vintages in ALFRED (a future step; the API key
required for that is the only reason it is not done here).
"""

import io
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from qmp.config import DEFAULT_END, DEFAULT_START, MACRO_DATA_DIR

# cosd/coed are required: without an explicit range the graph endpoint returns
# only that series' default chart window (3 years for some series), silently
# truncating history.
FRED_CSV = ("https://fred.stlouisfed.org/graph/fredgraph.csv"
            "?id={series_id}&cosd=1900-01-01&coed=2100-01-01")


@dataclass(frozen=True)
class SeriesSpec:
    series_id: str
    description: str
    release_lag_days: int
    frequency: str


# Lags are typical first-release delays measured from the START of the period.
FRED_SERIES: dict[str, SeriesSpec] = {
    "cpi": SeriesSpec("CPIAUCSL", "CPI, all items (SA)", 45, "monthly"),
    "core_cpi": SeriesSpec("CPILFESL", "CPI less food and energy (SA)", 45, "monthly"),
    "fed_funds": SeriesSpec("FEDFUNDS", "Effective federal funds rate", 35, "monthly"),
    "treasury_10y": SeriesSpec("DGS10", "10-year Treasury yield", 1, "daily"),
    "treasury_2y": SeriesSpec("DGS2", "2-year Treasury yield", 1, "daily"),
    "unemployment": SeriesSpec("UNRATE", "Unemployment rate", 38, "monthly"),
    "gdp": SeriesSpec("GDPC1", "Real GDP (chained 2017 dollars)", 120, "quarterly"),
    "industrial_production": SeriesSpec("INDPRO", "Industrial production index", 47, "monthly"),
    "sentiment": SeriesSpec("UMCSENT", "U. Michigan consumer sentiment", 30, "monthly"),
    # FRED serves the ICE BofA OAS series (BAMLH0A0HYM2) with only ~3 years of
    # history for licensing reasons, so the Moody's Baa-over-10-year spread is
    # used instead: same signal (credit stress), full history back to 1986.
    "credit_spread": SeriesSpec("BAA10Y", "Moody's Baa corporate yield less 10y Treasury",
                                1, "daily"),
    "vix": SeriesSpec("VIXCLS", "CBOE volatility index", 1, "daily"),
}


def _fetch_series(series_id: str, timeout: int = 60) -> pd.Series:
    url = FRED_CSV.format(series_id=series_id)
    with urllib.request.urlopen(url, timeout=timeout) as response:
        raw = response.read().decode()
    frame = pd.read_csv(io.StringIO(raw))
    date_column, value_column = frame.columns[0], frame.columns[1]
    frame[date_column] = pd.to_datetime(frame[date_column])
    # FRED writes "." for missing observations (holidays in daily series).
    values = pd.to_numeric(frame[value_column], errors="coerce")
    return pd.Series(values.values, index=frame[date_column], name=series_id).dropna()


def load_macro(names=None, start: str = DEFAULT_START, end: str = DEFAULT_END,
               cache_dir: Path = MACRO_DATA_DIR, refresh: bool = False) -> pd.DataFrame:
    """Macro series as columns, indexed by the period each observation describes.

    Series have different frequencies, so the result is a sparse outer join:
    a daily yield has a value most days, quarterly GDP only four times a year.
    Do not forward-fill here — `available_at` must see the real timestamps.
    """
    names = list(FRED_SERIES if names is None else names)
    unknown = set(names) - set(FRED_SERIES)
    if unknown:
        raise KeyError(f"unknown macro series {sorted(unknown)}; "
                       f"available: {sorted(FRED_SERIES)}")

    columns = {}
    for name in names:
        spec = FRED_SERIES[name]
        cache = Path(cache_dir) / f"{spec.series_id}.csv"
        if cache.exists() and not refresh:
            series = pd.read_csv(cache, index_col=0, parse_dates=True).squeeze("columns")
        else:
            series = _fetch_series(spec.series_id)
            cache.parent.mkdir(parents=True, exist_ok=True)
            series.to_csv(cache)
        columns[name] = series

    macro = pd.DataFrame(columns).sort_index()
    return macro.loc[str(start):str(end)]


def release_lags(names=None) -> pd.Series:
    names = list(FRED_SERIES if names is None else names)
    return pd.Series({name: FRED_SERIES[name].release_lag_days for name in names})


def available_at(macro: pd.DataFrame, lags: pd.Series | None = None) -> pd.DataFrame:
    """Re-index observations by the date they could first have been read.

    Each column is shifted forward by its own release lag, so the returned
    frame answers "what did the data look like on date d?" rather than "what do
    we now know about date d?".
    """
    lags = release_lags(macro.columns) if lags is None else lags
    shifted = []
    for column in macro.columns:
        series = macro[column].dropna()
        series.index = series.index + pd.Timedelta(days=int(lags[column]))
        shifted.append(series)
    return pd.concat(shifted, axis=1, sort=False).sort_index()


def as_of(macro_available: pd.DataFrame, dates) -> pd.DataFrame:
    """Latest released value of every series as of each date in `dates`.

    This is the function a backtest calls: forward-filling *after* the release
    shift can only ever carry information that had already been published.
    """
    dates = pd.DatetimeIndex(dates)
    return macro_available.sort_index().ffill().reindex(dates, method="ffill")


def load_nber_recessions(start: str = "1960-01-01", end: str = DEFAULT_END,
                         cache_dir: Path = MACRO_DATA_DIR, refresh: bool = False) -> pd.Series:
    """NBER recession indicator (1 = recession month), indexed by month end.

    For *evaluating* regime models only. NBER announces turning points many
    months after the fact, so this is never a feature.
    """
    cache = Path(cache_dir) / "USREC.csv"
    if cache.exists() and not refresh:
        series = pd.read_csv(cache, index_col=0, parse_dates=True).squeeze("columns")
    else:
        series = _fetch_series("USREC")
        cache.parent.mkdir(parents=True, exist_ok=True)
        series.to_csv(cache)
    series = series.loc[str(start):str(end)]
    series.index = series.index + pd.offsets.MonthEnd(0)
    return series.rename("recession")
