import numpy as np
import pandas as pd
import pytest

from stockml import evaluation as ev
from stockml.backtest import run_backtest
from stockml.config import CFG
from stockml.data import make_synthetic_prices
from stockml.models import BASELINE
from stockml.pipeline import run_ticker
from stockml.risk import (cvar_historical, max_drawdown, risk_table, var_historical)
from stockml.signals import research_signal


def test_metrics():
    y, p = np.array([1., -1., 2.]), np.zeros(3)
    assert ev.mae(y, p) == pytest.approx(4 / 3)
    assert ev.rmse(y, p) == pytest.approx(np.sqrt(2.0))
    assert np.isnan(ev.directional_accuracy(y, p))
    assert ev.directional_accuracy(y, np.array([1., 1., 1.])) == pytest.approx(2 / 3)


def test_backtest_costs_and_timing():
    idx = pd.bdate_range("2021-01-01", periods=4)
    ret = pd.Series([0.01, 0.02, -0.01, 0.00], index=idx)
    pos = pd.Series([1., 1., 0., 0.], index=idx)
    bt = run_backtest(ret, pos, commission_bps=5, slippage_bps=5)
    # 10 bps charged on entry (day 1) and exit (day 3) only
    assert bt["cost"].tolist() == pytest.approx([0.001, 0, 0.001, 0])
    assert bt["net"].tolist() == pytest.approx([0.009, 0.02, -0.001, 0.0])


def test_risk_measures():
    r = pd.Series([0.01, -0.02, 0.03, -0.05, 0.02, 0.0] * 50)
    assert max_drawdown(r) < 0
    assert var_historical(r, .99) >= var_historical(r, .95) > 0
    assert cvar_historical(r, .95) >= var_historical(r, .95) - 1e-12
    t = risk_table(pd.DataFrame({"A": r, "B": r * 0.5}))
    assert "Portfolio (EW)" in t.index


def test_signal_rules_are_transparent():
    p = make_synthetic_prices(["A"], "2018-01-01", "2020-12-31", seed=3)["A"]
    s = research_signal(p, 0.01, "Ridge", model_beats_baseline=False)
    assert s["components"][0][1] == 0                      # unreliable model ignored
    assert s["label"] in {"BUY", "NEUTRAL", "AVOID"} and len(s["components"]) == 4
    assert research_signal(p, 0.01, "Ridge", True)["components"][0][1] == 1


def test_pipeline_smoke_and_baseline_row():
    p = make_synthetic_prices(["A"], "2017-01-01", "2020-12-31", seed=4)["A"]
    r = run_ticker(p, "A", use_arima=False)
    m = r["metrics"].set_index("Model")
    assert m.loc[BASELINE, "RMSE gain vs baseline (%)"] == 0
    assert set(m.index) >= {BASELINE, "Ridge", "Random Forest", "Gradient Boosting"}
    assert len(r["preds"]) == len(r["test"])
    assert r["train_end"] < r["test_start"]


def test_leak_canary_is_detected():
    """If we deliberately leak the target, models should look 'too good' - the
    evaluation would expose it. Guards against silently breaking the baseline test."""
    from sklearn.linear_model import LinearRegression
    from stockml.features import make_dataset, split_chronological, feature_columns
    p = make_synthetic_prices(["A"], "2017-01-01", "2020-12-31", seed=5)["A"]
    ds = make_dataset(p); ds["leak"] = ds["target"]
    tr, te = split_chronological(ds)
    cols = feature_columns(ds)
    pred = LinearRegression().fit(tr[cols], tr["target"]).predict(te[cols])
    assert ev.rmse(te["target"], pred) < 0.01 * ev.rmse(te["target"], np.zeros(len(te)))


def test_arima_if_available():
    pytest.importorskip("statsmodels")
    from stockml.models import arima_one_step_oos
    y = np.random.default_rng(0).normal(0, 0.01, 600)
    pred, order = arima_one_step_oos(y[:480], y[480:])
    assert len(pred) == 120 and order[1] == 0
