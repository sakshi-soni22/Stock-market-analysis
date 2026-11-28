"""Metrics, baseline comparison and model-selection helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .models import BASELINE


def mae(y, p):  return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))
def rmse(y, p): return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def directional_accuracy(y, p):
    """Share of days where sign(pred) == sign(actual). NaN for an all-zero forecast."""
    y, p = np.asarray(y), np.asarray(p)
    if np.all(p == 0):
        return np.nan
    return float(np.mean(np.sign(y) == np.sign(p)))


def diebold_mariano(y, p_model, p_base):
    """One-step DM test on squared errors. Small p => model differs from baseline.
    A positive statistic means the model has the LOWER squared error."""
    d = (np.asarray(y) - np.asarray(p_base)) ** 2 - (np.asarray(y) - np.asarray(p_model)) ** 2
    if np.allclose(d, 0):
        return np.nan, np.nan
    stat = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    return float(stat), float(2 * (1 - stats.norm.cdf(abs(stat))))


def evaluate_models(test: pd.DataFrame, preds: pd.DataFrame, ticker: str = "") -> pd.DataFrame:
    """One row per model. ``preds`` columns = model names (must include the baseline)."""
    y = test["target"].values
    prev, actual_price = test["prev_price"].values, test["price"].values
    base = preds[BASELINE].values
    base_mae, base_rmse = mae(y, base), rmse(y, base)
    rows = []
    for name in preds.columns:
        p = preds[name].values
        price_pred = prev * (1 + p)
        m, r = mae(y, p), rmse(y, p)
        dm_stat, dm_p = (np.nan, np.nan) if name == BASELINE else diebold_mariano(y, p, base)
        rows.append({
            "Ticker": ticker, "Model": name, "N test": len(y),
            "MAE": m, "RMSE": r, "Directional acc.": directional_accuracy(y, p),
            "Price MAE ($)": mae(actual_price, price_pred),
            "Price RMSE ($)": rmse(actual_price, price_pred),
            "RMSE gain vs baseline (%)": 100 * (base_rmse - r) / base_rmse,
            "MAE gain vs baseline (%)": 100 * (base_mae - m) / base_mae,
            "Beats baseline": bool(name != BASELINE and r < base_rmse and m < base_mae),
            "DM p-value": dm_p,
        })
    return pd.DataFrame(rows)


def best_model_per_ticker(table: pd.DataFrame, exclude=()) -> pd.DataFrame:
    """Lowest RMSE among non-baseline models; also says whether it beats the baseline."""
    t = table[(table["Model"] != BASELINE) & (~table["Model"].isin(exclude))]
    idx = t.groupby("Ticker")["RMSE"].idxmin()
    out = t.loc[idx, ["Ticker", "Model", "MAE", "RMSE", "Directional acc.",
                      "RMSE gain vs baseline (%)", "Beats baseline"]]
    return out.reset_index(drop=True)


def gradient_boosting_decision(table: pd.DataFrame, min_improvement: float):
    """Keep GB only if it beats RF's RMSE by >= min_improvement on a majority of stocks."""
    piv = table.pivot(index="Ticker", columns="Model", values="RMSE")
    if "Gradient Boosting" not in piv or "Random Forest" not in piv:
        return False, 0, len(piv)
    rel = (piv["Random Forest"] - piv["Gradient Boosting"]) / piv["Random Forest"]
    wins = int((rel >= min_improvement).sum())
    return wins > len(piv) / 2, wins, len(piv)
