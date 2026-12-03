import numpy as np
import pandas as pd
import pytest

from creditscore.binning import MISSING, OTHER, FeatureBins, fit_categorical, fit_numeric, woe_table


@pytest.fixture()
def data():
    rng = np.random.default_rng(0)
    n = 20_000
    x = rng.uniform(0, 100, n)
    # risk rises with x, with noise; 5% missing values that are much riskier
    p = 0.05 + 0.15 * x / 100
    y = (rng.random(n) < p).astype(int)
    x = pd.Series(x)
    miss = rng.random(n) < 0.05
    x[miss] = np.nan
    y[miss] = (rng.random(miss.sum()) < 0.4).astype(int)
    return x, pd.Series(y)


def test_numeric_bins_are_monotonic_and_large_enough(data):
    x, y = data
    fb = fit_numeric("x", x, y, min_bin_share=0.05)
    t = fb.table.drop(index=MISSING)
    rates = t["bad_rate"].to_numpy()
    assert (np.diff(rates) >= 0).all() or (np.diff(rates) <= 0).all()
    assert (t["share"] >= 0.05 - 1e-9).all()
    assert len(t) >= 3  # the signal is strong enough to keep several bins


def test_missing_gets_its_own_bin_with_its_own_woe(data):
    x, y = data
    fb = fit_numeric("x", x, y)
    assert MISSING in fb.woe
    assert fb.woe[MISSING] < min(v for k, v in fb.woe.items() if k != MISSING)  # riskiest bin


def test_woe_sign_and_iv():
    labels = pd.Series(["a"] * 100 + ["b"] * 100)
    y = pd.Series([0] * 95 + [1] * 5 + [0] * 70 + [1] * 30)
    t = woe_table(labels, y)
    assert t.loc["a", "woe"] > 0 > t.loc["b", "woe"]  # positive WoE = safer than average
    assert t["iv"].sum() > 0.3


def test_rare_categories_are_pooled_and_unseen_levels_score_neutral():
    x = pd.Series(["RENT"] * 500 + ["MORTGAGE"] * 480 + ["NONE"] * 20)
    y = pd.Series(np.r_[np.zeros(450), np.ones(50), np.zeros(460), np.ones(20), np.zeros(15), np.ones(5)])
    fb = fit_categorical("home", x, y, min_bin_share=0.05)
    assert fb.levels["NONE"] == OTHER
    assert fb.transform(pd.Series(["NEVER_SEEN"])).iloc[0] == fb.woe[OTHER]
    unseen_numeric = FeatureBins(name="z", kind="numeric", edges=[1.0], woe={"< 1": 0.3, ">= 1": -0.2})
    assert unseen_numeric.transform(pd.Series([np.nan])).iloc[0] == 0.0  # no Missing bin learned -> neutral


def test_round_trip_through_dict(data):
    x, y = data
    fb = fit_numeric("x", x, y)
    back = FeatureBins.from_dict(fb.to_dict())
    assert (back.transform(x) == fb.transform(x)).all()
