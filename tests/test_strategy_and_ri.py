import numpy as np
import pandas as pd
import pytest

from creditscore import reject_inference, strategy
from creditscore.features import CATEGORICAL, NUMERIC


def test_expected_return_and_break_even():
    rm = strategy.ReturnModel(repaid_intercept=0.0, repaid_slope=1.5, charged_off=-0.4)
    # rate 12%: repaid return 18%; PD 10% -> 0.9*0.18 + 0.1*(-0.4) = 0.122
    assert rm.expected(0.10, 0.12) == pytest.approx(0.122)
    assert rm.expected(0.0, 0.12) > rm.expected(0.3, 0.12)


def test_realised_and_swap_sets_partition_the_book():
    df = pd.DataFrame({"net_return": [100.0, -400.0, 50.0, 80.0], "funded_amount": [1000.0] * 4,
                       "is_bad": [0, 1, 0, 0]})
    champ = np.array([True, True, False, True])
    chall = np.array([True, False, True, True])
    s = strategy.swap_sets(df, champ, chall, cost=0.05)
    assert s["loans"].sum() == 4
    assert s["profit"].sum() == pytest.approx(df["net_return"].sum() - 0.05 * 4000)
    r = strategy.realised(df, chall, cost=0.0)
    assert r["profit"] == pytest.approx(230.0)
    assert r["profit_vs_approve_all"] == pytest.approx(230.0 - (-170.0))


def _synthetic_book(n=12_000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.normal(size=n) for c in NUMERIC})
    for c in CATEGORICAL:
        df[c] = rng.choice(["a", "b", "c"], n)
    hidden = rng.normal(size=n)  # information the old policy saw and the model does not
    logit = -2.0 + 0.6 * df["revol_util"] - 0.5 * df["annual_income"] + 0.8 * hidden
    df["is_bad"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    declined = pd.Series(hidden + 0.3 * df["revol_util"] > 1.0)
    return df, declined


def test_reject_inference_runs_and_fuzzy_matches_accepts_only():
    df, declined = _synthetic_book()
    models = reject_inference.run(df, declined, min_iv=0.005)
    assert set(models) == {"accepts_only", "hard_cutoff", "fuzzy_augmentation", "parceling", "full_information"}
    a = models["accepts_only"].score(df)
    f = models["fuzzy_augmentation"].score(df)
    # Fuzzy augmentation with the accepts-only PDs adds no information to a logistic model.
    assert np.corrcoef(a, f)[0, 1] > 0.999
    # The accepts-only model under-predicts risk among the declined, who were selected on hidden risk.
    p = models["accepts_only"].prob_bad(a)
    assert p[declined.to_numpy()].mean() < df.loc[declined, "is_bad"].mean()
