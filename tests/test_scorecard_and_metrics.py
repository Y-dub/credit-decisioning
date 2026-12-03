import numpy as np
import pandas as pd
import pytest

from creditscore.binning import fit_all
from creditscore.metrics import gini, ks, psi
from creditscore.scorecard import BASE_ODDS, BASE_SCORE, PDO, Scorecard


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(1)
    n = 30_000
    df = pd.DataFrame({
        "util": rng.uniform(0, 1, n),
        "income": rng.lognormal(10.8, 0.5, n),
        "purpose": rng.choice(["debt", "card", "business"], n, p=[0.6, 0.3, 0.1]),
    })
    logit = -2.4 + 1.5 * df["util"] - 0.6 * (np.log(df["income"]) - 10.8) + 0.8 * (df["purpose"] == "business")
    df["is_bad"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    bins = fit_all(df, df["is_bad"], ["util", "income"], ["purpose"])
    sc = Scorecard(["util", "income", "purpose"], bins).fit(df, df["is_bad"])
    return df, sc


def test_score_is_sum_of_points_and_ranks_risk(fitted):
    df, sc = fitted
    pts = sc.feature_points(df)
    assert np.allclose(pts.sum(axis=1), sc.score(df))
    assert gini(df["is_bad"], -sc.score(df)) > 0.2


def test_scaling(fitted):
    _, sc = fitted
    # BASE_SCORE <-> odds BASE_ODDS:1, +PDO doubles the odds
    p0 = sc.prob_bad(BASE_SCORE)
    p1 = sc.prob_bad(BASE_SCORE + PDO)
    assert (1 - p0) / p0 == pytest.approx(BASE_ODDS)
    assert ((1 - p1) / p1) / ((1 - p0) / p0) == pytest.approx(2.0)


def test_pd_is_calibrated_in_sample(fitted):
    df, sc = fitted
    assert sc.prob_bad(sc.score(df)).mean() == pytest.approx(df["is_bad"].mean(), abs=0.005)


def test_reasons_name_the_costliest_features(fitted):
    df, sc = fitted
    worst = df.loc[[sc.score(df).idxmin()]]
    reasons = sc.reasons(worst)
    assert reasons and reasons[0]["points_below_best"] > 0
    best = df.loc[[sc.score(df).idxmax()]]
    assert sum(r["points_below_best"] for r in sc.reasons(best)) < sum(r["points_below_best"] for r in reasons)


def test_json_round_trip_gives_identical_scores(fitted, tmp_path):
    df, sc = fitted
    sc.to_json(tmp_path / "m.json")
    back, _ = Scorecard.from_json(tmp_path / "m.json")
    assert np.allclose(back.score(df), sc.score(df))


def test_metrics_known_values():
    y = np.array([0, 0, 1, 1])
    assert gini(y, [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert gini(y, [0.9, 0.8, 0.2, 0.1]) == pytest.approx(-1.0)
    assert ks(y, [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    a = rng.normal(size=50_000)
    assert psi(a, rng.normal(size=50_000)) < 0.01
    assert psi(a, rng.normal(1, 1, 50_000)) > 0.25
