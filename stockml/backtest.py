"""Long / cash backtest of predicted returns, with transaction costs and slippage.

Timing: the prediction for day d uses data up to the close of d-1. If it is
positive we hold the stock during day d (trade at the d-1 close), otherwise we
hold cash (0% return). Costs are charged on turnover:

    net_d = position_d * ret_d - (commission + slippage) * |position_d - position_{d-1}|
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CFG
from .risk import max_drawdown


def run_backtest(returns: pd.Series, position: pd.Series,
                 commission_bps=CFG.commission_bps, slippage_bps=CFG.slippage_bps) -> pd.DataFrame:
    cost_rate = (commission_bps + slippage_bps) / 1e4
    turnover = position.diff().abs()
    turnover.iloc[0] = abs(position.iloc[0])          # buying in from cash costs too
    gross = position * returns
    cost = turnover * cost_rate
    net = gross - cost
    return pd.DataFrame({"position": position, "turnover": turnover, "gross": gross,
                         "cost": cost, "net": net, "equity": (1 + net).cumprod()})


def signal_from_predictions(pred: pd.Series, threshold=CFG.signal_threshold) -> pd.Series:
    return (pred > threshold).astype(float)           # 1 = Buy/hold stock, 0 = Hold cash


def performance_stats(bt: pd.DataFrame, rf=CFG.risk_free_annual) -> dict:
    r = bt["net"]
    n = len(r)
    ann = CFG.trading_days
    total = float(bt["equity"].iloc[-1] - 1)
    cagr = (1 + total) ** (ann / n) - 1 if n else np.nan
    vol = float(r.std() * np.sqrt(ann))
    sharpe = float((r.mean() * ann - rf) / vol) if vol > 0 else np.nan
    return {"Total return": total, "CAGR": cagr, "Ann. volatility": vol, "Sharpe": sharpe,
            "Max drawdown": max_drawdown(r), "Exposure": float(bt["position"].mean()),
            "Trades": int((bt["turnover"] > 0).sum()), "Total costs": float(bt["cost"].sum())}


def backtest_models(test: pd.DataFrame, preds: pd.DataFrame, threshold=CFG.signal_threshold):
    """Backtest each model's signals plus buy-and-hold on the UNSEEN test period."""
    ret = test["target"]
    curves, stats = {}, {}
    hold = run_backtest(ret, pd.Series(1.0, index=ret.index))
    curves["Buy & hold"], stats["Buy & hold"] = hold, performance_stats(hold)
    for m in preds.columns:
        if m == "Zero-return baseline":
            continue
        pos = signal_from_predictions(preds[m], threshold)
        bt = run_backtest(ret, pos)
        curves[m], stats[m] = bt, performance_stats(bt)
    return curves, pd.DataFrame(stats).T
