"""Models. Every model predicts the SAME target: next-day simple return.

* Zero-return baseline  - predicts 0 every day
* ARIMA(p,0,q)          - fitted on training returns only, one-step-ahead forecasts
* Ridge                 - StandardScaler is inside the pipeline (fit on train only)
* Random Forest / Gradient Boosting - conservative, regularised settings
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import CFG

BASELINE = "Zero-return baseline"


def make_ridge(seed=CFG.seed):
    pipe = Pipeline([("scale", StandardScaler()), ("ridge", Ridge())])
    grid = {"ridge__alpha": [1, 10, 100, 1000, 10000]}
    # alpha tuned with expanding-window CV INSIDE the training set only
    return GridSearchCV(pipe, grid, cv=TimeSeriesSplit(n_splits=5),
                        scoring="neg_root_mean_squared_error")


def make_rf(seed=CFG.seed):
    return RandomForestRegressor(n_estimators=300, max_depth=4, min_samples_leaf=30,
                                 max_features=0.5, n_jobs=-1, random_state=seed)


def make_gb(seed=CFG.seed):
    return GradientBoostingRegressor(n_estimators=200, learning_rate=0.03, max_depth=2,
                                     subsample=0.8, min_samples_leaf=30, random_state=seed)


SKLEARN_MODELS = {"Ridge": make_ridge, "Random Forest": make_rf, "Gradient Boosting": make_gb}


# ----------------------------------------------------------------------------- ARIMA
def _arima_cls():
    from statsmodels.tsa.arima.model import ARIMA
    return ARIMA


def select_arima_order(y_train: np.ndarray, max_p=2, max_q=2):
    """Pick (p, q) by AIC on TRAIN returns only. d=0 because returns are stationary."""
    ARIMA = _arima_cls()
    y = np.asarray(y_train) * 100.0   # percent scale: better numerical behaviour
    best, best_aic = (0, 0), np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p, q in itertools.product(range(max_p + 1), range(max_q + 1)):
            try:
                aic = ARIMA(y, order=(p, 0, q), trend="c").fit().aic
            except Exception:
                continue
            if aic < best_aic:
                best, best_aic = (p, q), aic
    return best


def arima_one_step_oos(y_train: np.ndarray, y_test: np.ndarray):
    """Fit on train; produce one-step-ahead forecasts across the test period.

    Parameters are frozen after training. ``append(refit=False)`` only updates the
    filter state with each newly observed return, so the forecast for day d uses
    returns up to d-1 and nothing else. Returns (predictions, order).
    """
    ARIMA = _arima_cls()
    p, q = select_arima_order(y_train)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = ARIMA(np.asarray(y_train) * 100.0, order=(p, 0, q), trend="c").fit()
        ext = res.append(np.asarray(y_test) * 100.0, refit=False)
        n0, n1 = len(y_train), len(y_train) + len(y_test)
        pred = np.asarray(ext.predict(start=n0, end=n1 - 1)) / 100.0
    return pred, (p, 0, q)


def arima_next_day(y_all: np.ndarray, order) -> float:
    ARIMA = _arima_cls()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = ARIMA(np.asarray(y_all) * 100.0, order=order, trend="c").fit()
        return float(np.asarray(res.forecast(1))[0]) / 100.0
