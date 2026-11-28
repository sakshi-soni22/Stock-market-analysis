"""Financial risk measures. All inputs are daily simple-return Series."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .config import CFG


def annualised_volatility(r): return float(r.std() * np.sqrt(CFG.trading_days))
def annualised_return(r):     return float((1 + r).prod() ** (CFG.trading_days / len(r)) - 1)


def sharpe_ratio(r, rf=CFG.risk_free_annual):
    vol = annualised_volatility(r)
    return float((r.mean() * CFG.trading_days - rf) / vol) if vol > 0 else np.nan


def drawdown_series(r):
    eq = (1 + r).cumprod()
    return eq / eq.cummax() - 1


def max_drawdown(r): return float(drawdown_series(r).min())


def var_historical(r, level=0.95):
    """1-day VaR as a positive loss fraction (e.g. 0.03 = 3%)."""
    return float(-np.percentile(r.dropna(), 100 * (1 - level)))


def var_parametric(r, level=0.95):
    return float(-(r.mean() + stats.norm.ppf(1 - level) * r.std()))


def cvar_historical(r, level=0.95):
    cut = -var_historical(r, level)
    return float(-r[r <= cut].mean())


def equal_weight_portfolio(returns: pd.DataFrame) -> pd.Series:
    """Equal-weight portfolio, rebalanced daily."""
    return returns.mean(axis=1).rename("Portfolio (EW)")


def risk_table(returns: pd.DataFrame, include_portfolio=True) -> pd.DataFrame:
    data = returns.copy()
    if include_portfolio:
        data["Portfolio (EW)"] = equal_weight_portfolio(returns)
    rows = {}
    for c in data:
        r = data[c].dropna()
        rows[c] = {"Ann. return": annualised_return(r), "Ann. volatility": annualised_volatility(r),
                   "Sharpe": sharpe_ratio(r), "Max drawdown": max_drawdown(r),
                   "VaR 95% (1d)": var_historical(r, .95), "VaR 99% (1d)": var_historical(r, .99),
                   "CVaR 95% (1d)": cvar_historical(r, .95),
                   "Parametric VaR 95%": var_parametric(r, .95)}
    return pd.DataFrame(rows).T
