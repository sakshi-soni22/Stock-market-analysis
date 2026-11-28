"""Transparent rule-based Buy / Neutral / Avoid research signal.

Score = sum of four rule outputs. Every rule and its contribution is returned so
the dashboard can show exactly why a label was produced.

 R1 Model forecast  +1 / 0 / -1  next-day forecast above / inside / below +-threshold.
                    Counted ONLY if the best model beat the zero-return baseline on
                    the test set (lower MAE and RMSE, Diebold-Mariano p < 0.10); otherwise 0 ("not reliable").
 R2 Trend           +1 close > SMA50 > SMA200 ; -1 close < SMA50 < SMA200 ; else 0
 R3 Drawdown        -1 if price is >20% below its 252-day high ; else 0
 R4 Volatility      -1 if 21-day volatility is above its own 90th percentile ; else 0

 score >= +2  -> BUY    score <= -2 -> AVOID    otherwise -> NEUTRAL
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CFG


def research_signal(price: pd.Series, predicted_return: float, model_name: str,
                    model_beats_baseline: bool, cfg=CFG) -> dict:
    ret = price.pct_change()
    comps = []

    # R1
    t = cfg.signal_return_threshold
    if not model_beats_baseline:
        s1, why = 0, f"{model_name} is not reliably better than the zero-return baseline out-of-sample -> ignored"
    elif predicted_return > t:
        s1, why = 1, f"forecast {predicted_return:+.3%} > +{t:.2%}"
    elif predicted_return < -t:
        s1, why = -1, f"forecast {predicted_return:+.3%} < -{t:.2%}"
    else:
        s1, why = 0, f"forecast {predicted_return:+.3%} within +-{t:.2%}"
    comps.append(("R1 Model forecast", s1, why))

    # R2
    sma50, sma200, last = price.rolling(50).mean().iloc[-1], price.rolling(200).mean().iloc[-1], price.iloc[-1]
    if last > sma50 > sma200:   s2, why = 1, "close > SMA50 > SMA200 (uptrend)"
    elif last < sma50 < sma200: s2, why = -1, "close < SMA50 < SMA200 (downtrend)"
    else:                       s2, why = 0, "mixed trend"
    comps.append(("R2 Trend", s2, why))

    # R3
    dd = last / price.rolling(252, min_periods=60).max().iloc[-1] - 1
    s3 = -1 if dd < -0.20 else 0
    comps.append(("R3 Drawdown", s3, f"{dd:.1%} from 252-day high"))

    # R4
    vol = ret.rolling(21).std() * np.sqrt(cfg.trading_days)
    p90, cur = vol.quantile(0.90), vol.iloc[-1]
    s4 = -1 if cur > p90 else 0
    comps.append(("R4 Volatility", s4, f"21d vol {cur:.1%} vs 90th pct {p90:.1%}"))

    score = sum(c[1] for c in comps)
    label = "BUY" if score >= cfg.buy_score else "AVOID" if score <= cfg.avoid_score else "NEUTRAL"
    return {"label": label, "score": score, "components": comps}
