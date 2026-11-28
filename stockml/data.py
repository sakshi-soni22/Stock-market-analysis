"""Data loading, quality checks and cleaning.

All tickers are downloaded together over ONE common date window using
split/dividend-adjusted closing prices (yfinance ``auto_adjust=True``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CFG, DATA_DIR


def download_prices(tickers, start, end=None) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False, group_by="column")
    if raw is None or raw.empty:
        raise RuntimeError("yfinance returned no data (check internet / tickers).")
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    return close[list(tickers)]


def make_synthetic_prices(tickers, start="2015-01-01", end="2025-12-31", seed=0) -> pd.DataFrame:
    """Correlated geometric-random-walk prices. ONLY for tests / offline demos."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    n, k = len(idx), len(tickers)
    market = rng.normal(0.0004, 0.010, n)
    rets = np.column_stack([0.6 * market + rng.normal(0.0003 + 0.0001 * i, 0.012, n)
                            for i in range(k)])
    return pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=idx, columns=list(tickers))


def load_prices(tickers=None, start=None, end=None, refresh=False, synthetic=False):
    """Return (prices, source). Uses data/prices.csv as a cache unless refresh=True."""
    tickers = list(tickers or CFG.tickers)
    start = start or CFG.start_date
    end = end or CFG.end_date
    if synthetic:
        return make_synthetic_prices(tickers, start), "synthetic"
    cache = DATA_DIR / "prices.csv"
    if cache.exists() and not refresh:
        df = pd.read_csv(cache, index_col=0, parse_dates=True)
        if set(tickers) <= set(df.columns):
            return df[tickers], "cache"
    df = download_prices(tickers, start, end)
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(cache)
    return df, "yfinance"


def clean_prices(raw: pd.DataFrame, max_ffill: int = 3, extreme_move: float = 0.25):
    """Check and clean prices. Returns (clean_df, quality_report).

    * duplicate dates dropped (first kept)
    * forward-fill only (uses past data only), at most ``max_ffill`` days
    * rows still containing NaN afterwards are dropped (common window)
    * non-positive prices are reported and set to NaN before filling
    """
    df = raw.copy().sort_index()
    report = {
        "rows_raw": len(df),
        "start": str(df.index.min().date()), "end": str(df.index.max().date()),
        "missing_per_ticker": df.isna().sum().to_dict(),
        "duplicate_dates": int(df.index.duplicated().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "non_positive_prices": int((df <= 0).sum().sum()),
    }
    df = df[~df.index.duplicated(keep="first")]
    df = df.mask(df <= 0)
    df = df.ffill(limit=max_ffill).dropna(how="any")
    rets = df.pct_change().abs()
    report["extreme_moves_over_25pct"] = (rets > extreme_move).sum().to_dict()
    report["rows_clean"] = len(df)
    report["rows_dropped"] = report["rows_raw"] - len(df)
    return df, report
