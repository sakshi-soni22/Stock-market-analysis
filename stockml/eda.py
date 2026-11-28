"""Exploratory plots (saved as PNG by run_pipeline.py)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from .config import CFG
from .features import daily_returns, rolling_volatility


def eda_summary(prices):
    r = daily_returns(prices).dropna()
    ann = CFG.trading_days
    return (r.agg(["mean", "std", "skew", "kurt", "min", "max"]).T
            .assign(ann_return=r.mean() * ann, ann_vol=r.std() * np.sqrt(ann))
            .rename(columns={"mean": "mean_daily", "std": "std_daily", "kurt": "excess_kurtosis"}))


def make_all_plots(prices, outdir):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    r = daily_returns(prices).dropna()

    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    prices.plot(ax=ax[0], title="Adjusted close (USD)"); ax[0].set_yscale("log")
    (100 * prices / prices.iloc[0]).plot(ax=ax[1], title="Rebased to 100 (log scale)"); ax[1].set_yscale("log")
    fig.tight_layout(); fig.savefig(out / "01_prices.png", dpi=130); plt.close(fig)

    fig, axes = plt.subplots(len(r.columns), 1, figsize=(13, 2.2 * len(r.columns)), sharex=True)
    for a, c in zip(np.atleast_1d(axes), r.columns):
        a.plot(r.index, r[c], lw=0.6); a.set_ylabel(c)
    np.atleast_1d(axes)[0].set_title("Daily returns")
    fig.tight_layout(); fig.savefig(out / "02_daily_returns.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 5))
    for c in r.columns:
        rolling_volatility(r[c], (21,))["roll_vol_21"].plot(ax=ax, label=c, lw=1)
    ax.set_title("21-day rolling volatility (annualised)"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "03_rolling_volatility.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.heatmap(r.corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation of daily returns")
    fig.tight_layout(); fig.savefig(out / "04_correlation_heatmap.png", dpi=130); plt.close(fig)

    s = eda_summary(prices)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(s["ann_vol"], s["ann_return"], s=80)
    for t, row in s.iterrows():
        ax.annotate(t, (row["ann_vol"], row["ann_return"]), xytext=(5, 5), textcoords="offset points")
    ax.set_xlabel("Annualised volatility"); ax.set_ylabel("Annualised mean return")
    ax.set_title("Risk vs return"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "05_risk_return.png", dpi=130); plt.close(fig)
