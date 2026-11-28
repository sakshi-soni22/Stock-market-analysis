"""Returns, rolling statistics and the leakage-safe model dataset.

LEAKAGE RULE
------------
Every feature in a row dated ``d`` is computed from information available at the
close of day ``d-1`` or earlier. The target of row ``d`` is the simple return
earned on day ``d`` (close[d-1] -> close[d]). This is guaranteed by building all
features "as of close t" and then shifting the whole block by one row.
tests/test_features.py verifies it by truncating the price history.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CFG


def daily_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    return prices.pct_change()


def rolling_returns(prices, windows=CFG.roll_return_windows) -> pd.DataFrame:
    """Compounded return over the trailing ``w`` days (uses past data only)."""
    return pd.DataFrame({f"roll_ret_{w}": prices.pct_change(w) for w in windows})


def rolling_volatility(returns, windows=(21, 63), annualise=True) -> pd.DataFrame:
    f = np.sqrt(CFG.trading_days) if annualise else 1.0
    return pd.DataFrame({f"roll_vol_{w}": returns.rolling(w).std() * f for w in windows})


def build_features_asof(price: pd.Series) -> pd.DataFrame:
    """Features known at the CLOSE of each date t (not yet shifted)."""
    ret = price.pct_change()
    cols = {}
    for k in range(1, CFG.return_lags + 1):
        cols[f"ret_lag{k}"] = ret.shift(k - 1)          # lag1 = return of day t
    for w in CFG.roll_windows:
        cols[f"roll_mean_{w}"] = ret.rolling(w).mean()
        cols[f"roll_vol_{w}"] = ret.rolling(w).std()
    for w in CFG.roll_return_windows:
        cols[f"roll_ret_{w}"] = price.pct_change(w)
    cols["dist_sma_50"] = price / price.rolling(50).mean() - 1
    cols["drawdown_63"] = price / price.rolling(63).max() - 1
    return pd.DataFrame(cols)


def build_features(price: pd.Series) -> pd.DataFrame:
    """Features usable to predict the return of the NEXT row (shifted by one day)."""
    return build_features_asof(price).shift(1)


def make_dataset(price: pd.Series) -> pd.DataFrame:
    """Rows indexed by the date being predicted.

    columns: features..., target (return on that date), price, prev_price
    """
    df = build_features(price)
    df["target"] = price.pct_change()
    df["price"] = price
    df["prev_price"] = price.shift(1)
    return df.dropna()


def split_chronological(df: pd.DataFrame, test_fraction: float = CFG.test_fraction):
    """Oldest rows -> train, newest rows -> test. No shuffling, no overlap."""
    n_test = int(round(len(df) * test_fraction))
    cut = len(df) - n_test
    return df.iloc[:cut], df.iloc[cut:]


def feature_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c not in ("target", "price", "prev_price")]
