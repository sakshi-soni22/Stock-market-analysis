"""End-to-end pipeline: one ticker -> results dict; all tickers -> comparison tables."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import evaluation as ev
from .backtest import backtest_models
from .config import CFG
from .features import (build_features_asof, daily_returns, feature_columns,
                       make_dataset, split_chronological)
from .models import BASELINE, SKLEARN_MODELS, arima_next_day, arima_one_step_oos
from .risk import equal_weight_portfolio, risk_table
from .signals import research_signal


def run_ticker(price: pd.Series, ticker: str, cfg=CFG, use_arima=True) -> dict:
    df = make_dataset(price)
    train, test = split_chronological(df, cfg.test_fraction)
    cols = feature_columns(df)
    Xtr, ytr, Xte = train[cols], train["target"], test[cols]

    preds = pd.DataFrame({BASELINE: np.zeros(len(test))}, index=test.index)
    arima_order = None
    if use_arima:
        p, arima_order = arima_one_step_oos(ytr.values, test["target"].values)
        preds["ARIMA"] = p
    fitted = {}
    for name, factory in SKLEARN_MODELS.items():
        m = factory(cfg.seed).fit(Xtr, ytr)
        preds[name] = m.predict(Xte)
        fitted[name] = m

    metrics = ev.evaluate_models(test, preds, ticker)
    curves, bt_stats = backtest_models(test, preds, cfg.signal_threshold)

    # ---- live next-day forecast: refit on ALL history, features as of the last close
    x_last = build_features_asof(price).iloc[[-1]][cols]
    nxt = {BASELINE: 0.0}
    if use_arima:
        nxt["ARIMA"] = arima_next_day(df["target"].values, arima_order)
    for name, factory in SKLEARN_MODELS.items():
        nxt[name] = float(factory(cfg.seed).fit(df[cols], df["target"]).predict(x_last)[0])

    rf = fitted["Random Forest"]
    importance = pd.Series(rf.feature_importances_, index=cols).sort_values(ascending=False)
    return {"ticker": ticker, "price": price, "dataset": df, "train_end": train.index[-1],
            "test_start": test.index[0], "test": test, "preds": preds, "metrics": metrics,
            "curves": curves, "bt_stats": bt_stats, "next_day": nxt,
            "next_date": price.index[-1] + pd.offsets.BDay(1), "arima_order": arima_order,
            "importance": importance}


def run_all(prices: pd.DataFrame, cfg=CFG, use_arima=True) -> dict:
    per = {t: run_ticker(prices[t], t, cfg, use_arima) for t in prices.columns}
    table = pd.concat([r["metrics"] for r in per.values()], ignore_index=True)
    gb_keep, wins, n = ev.gradient_boosting_decision(table, cfg.gb_min_improvement)
    exclude = () if gb_keep else ("Gradient Boosting",)
    best = ev.best_model_per_ticker(table, exclude=exclude)

    rets = daily_returns(prices).dropna()
    test_start = max(r["test_start"] for r in per.values())
    risk_full = risk_table(rets)
    risk_test = risk_table(rets.loc[test_start:])

    # portfolio of best-model strategies vs equal-weight buy & hold (test period)
    strat, hold = {}, {}
    for t, r in per.items():
        m = best.set_index("Ticker").loc[t, "Model"]
        strat[t] = r["curves"][m]["net"]
        hold[t] = r["curves"]["Buy & hold"]["net"]
    port = pd.DataFrame({
        "Strategy portfolio (best model per stock)": pd.DataFrame(strat).mean(axis=1),
        "Buy & hold portfolio (EW)": pd.DataFrame(hold).mean(axis=1)}).dropna()

    signals = {}
    for t, r in per.items():
        row = best.set_index("Ticker").loc[t]
        dm_p = r["metrics"].set_index("Model").loc[row["Model"], "DM p-value"]
        reliable = bool(row["Beats baseline"]) and bool(dm_p < cfg.signal_dm_alpha)
        signals[t] = research_signal(prices[t], r["next_day"].get(row["Model"], 0.0),
                                     row["Model"], reliable, cfg)
    return {"per_ticker": per, "comparison": table, "best": best,
            "gb_decision": {"kept": gb_keep, "wins": wins, "n": n},
            "risk_full": risk_full, "risk_test": risk_test,
            "portfolio_curves": port, "signals": signals, "returns": rets}
