import numpy as np
import pandas as pd

from stockml.data import clean_prices, make_synthetic_prices
from stockml.features import (build_features, feature_columns, make_dataset,
                              split_chronological)


def _price():
    return make_synthetic_prices(["A"], "2018-01-01", "2020-12-31", seed=1)["A"]


def test_features_use_only_past_data():
    """Changing/removing FUTURE prices must not change any earlier feature row."""
    p = _price()
    cut = p.index[400]
    full = build_features(p)
    truncated = build_features(p.loc[:cut])
    pd.testing.assert_frame_equal(full.loc[:cut].dropna(), truncated.dropna())
    tampered = p.copy()
    tampered.loc[tampered.index > cut] *= 10          # wreck the future
    pd.testing.assert_frame_equal(full.loc[:cut].dropna(), build_features(tampered).loc[:cut].dropna())


def test_features_do_not_contain_target():
    ds = make_dataset(_price())
    for c in feature_columns(ds):
        assert not np.allclose(ds[c].values, ds["target"].values)
    # lag1 on date d must equal the target of the previous row
    assert np.allclose(ds["ret_lag1"].iloc[1:].values, ds["target"].iloc[:-1].values)


def test_split_is_chronological_and_disjoint():
    ds = make_dataset(_price())
    tr, te = split_chronological(ds, 0.2)
    assert tr.index.max() < te.index.min()
    assert len(tr) + len(te) == len(ds)
    assert abs(len(te) / len(ds) - 0.2) < 0.01


def test_clean_prices_handles_duplicates_and_gaps():
    p = make_synthetic_prices(["A", "B"], "2020-01-01", "2020-06-30", seed=2)
    dirty = pd.concat([p, p.iloc[[5]]]).sort_index()
    dirty.iloc[10, 0] = np.nan
    clean, rep = clean_prices(dirty)
    assert rep["duplicate_dates"] == 1 and not clean.isna().any().any()
    assert clean.index.is_unique
