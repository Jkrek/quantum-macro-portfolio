"""Project-wide constants: investment universe, date range, paths."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MARKET_DATA_DIR = DATA_DIR / "market"
MACRO_DATA_DIR = DATA_DIR / "macro"
RESULTS_DIR = PROJECT_ROOT / "results"

TRADING_DAYS = 252

# Fixed end date keeps experiments reproducible; bump deliberately.
DEFAULT_START = "2010-01-01"
DEFAULT_END = "2026-09-01"

FULL_UNIVERSE = {
    "SPY": "U.S. large-cap equities",
    "QQQ": "Technology/growth",
    "IWM": "Small-cap equities",
    "TLT": "Long-term U.S. Treasuries",
    "IEF": "Intermediate Treasuries",
    "GLD": "Gold",
    "VNQ": "Real estate",
    "DBC": "Commodities",
    "EFA": "Developed international equities",
    "EEM": "Emerging market equities",
    "HYG": "High-yield credit",
    "LQD": "Investment-grade credit",
    "XLE": "Energy sector",
    "XLF": "Financials sector",
    "XLU": "Utilities sector",
    "XLV": "Health care sector",
}

# Order used when growing the universe in scaling experiments (5 -> 16 qubits).
SCALING_ORDER = ["SPY", "QQQ", "TLT", "GLD", "IWM", "IEF", "VNQ", "DBC",
                 "EFA", "EEM", "HYG", "LQD", "XLE", "XLF", "XLU", "XLV"]

# First quantum experiment: choose K of these five.
FIRST_UNIVERSE = ["SPY", "QQQ", "TLT", "GLD", "IWM"]
