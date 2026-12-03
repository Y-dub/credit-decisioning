"""The README's claims, checked on the real data (skipped until dbt has built data/credit.duckdb)."""

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DB = Path(os.environ.get("CREDIT_DUCKDB_PATH", ROOT / "data" / "credit.duckdb"))
pytestmark = pytest.mark.skipif(not DB.exists(), reason="dbt warehouse not built")


@pytest.fixture(scope="module")
def r():
    from run_pipeline import run

    return run(DB, out=None, charts=False, quiet=True)


def test_model_comparison(r):
    g = r["model_comparison"].set_index("model")["gini_test"]
    sc, gbm, grade, combo = g.iloc[0], g.iloc[1], g.iloc[2], g.iloc[3]
    assert 0.22 < sc < gbm < grade < combo  # challenger beats the champion; GBM beats the scorecard
    wg = r["within_grade"].set_index("lc_grade")
    assert (wg.loc[["B", "C", "D", "E"], "gini_scorecard"] > wg.loc[["B", "C", "D", "E"], "gini_sub_grade"]).all()


def test_stable_and_calibrated(r):
    s = r["stability"].iloc[0]
    assert s["psi_score_dev_to_test"] < 0.1
    assert abs(s["challenger_mean_pd_test"] - s["actual_bad_rate_test"]) < 0.01


def test_reject_inference_findings(r):
    ri = r["reject_inference"].set_index("method")
    assert ri.loc["accepts_only", "gini_test"] >= ri[["gini_test"]].drop(index="accepts_only").max().iloc[0] - 0.001
    region = ri["actual_bad_rate_declined_region"].iloc[0]
    assert ri.loc["accepts_only", "predicted_bad_rate_declined_region"] < region - 0.04  # under-predicts
    assert ri.loc["full_information", "predicted_bad_rate_declined_region"] < region  # even with all outcomes


def test_strategy_findings(r):
    p = r["policy_by_cost"].set_index(["cost", "policy"])["profit_vs_approve_all"]
    assert abs(p[(0.0, "challenger: sub-grade + scorecard PD")]) < 0.5e6  # at zero cost, approve-all ~ optimal
    assert p[(0.10, "challenger: sub-grade + scorecard PD")] > p[(0.10, "champion: sub-grade PD")] > 0


def test_location_exclusion_costs_little(r):
    loc = r["location_ablation"].iloc[0]
    assert loc["gini_test_with_state"] - loc["gini_test_without_state"] < 0.005
