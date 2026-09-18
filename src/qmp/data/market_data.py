"""Download, cache, and transform ETF price history."""

from pathlib import Path

import numpy as np
import pandas as pd

from qmp.config import DEFAULT_END, DEFAULT_START, MARKET_DATA_DIR


def load_prices(
    tickers,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    cache_dir: Path = MARKET_DATA_DIR,
    refresh: bool = False,
) -> pd.DataFrame:
    """Adjusted close prices (dividends/splits included), one column per ticker.

    Rows where any ticker is missing are dropped so every asset shares the
    same history. Results are cached as CSV so experiments don't re-download.
    """
    tickers = list(tickers)
    cache = Path(cache_dir) / f"prices_{'_'.join(sorted(tickers))}_{start}_{end}.csv"

    if cache.exists() and not refresh:
        prices = pd.read_csv(cache, index_col=0, parse_dates=True)
    else:
        import yfinance as yf

        raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
        if raw.empty:
            raise RuntimeError(f"No price data returned for {tickers}")
        prices = raw["Close"]
        if isinstance(prices, pd.Series):
            prices = prices.to_frame(tickers[0])
        prices = prices.dropna(how="any")
        cache.parent.mkdir(parents=True, exist_ok=True)
        prices.to_csv(cache)

    return prices[tickers]


def compute_returns(prices: pd.DataFrame, log: bool = False) -> pd.DataFrame:
    """Period returns r_t = (P_t - P_{t-1}) / P_{t-1}, or log returns."""
    if log:
        return np.log(prices).diff().dropna()
    return prices.pct_change().dropna()
