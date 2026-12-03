import pytest
from fastapi.testclient import TestClient

from creditscore.api.app import app, recent_scores

client = TestClient(app)

GOOD = {"loan_amount": 10000, "annual_income": 85000, "emp_length_years": 8, "home_ownership": "MORTGAGE",
        "verification_status": "Verified", "purpose": "credit_card", "dti": 9.0, "credit_history_months": 220,
        "revol_util": 0.2, "lc_sub_grade": "B2", "interest_rate": 0.12}
RISKY = {**GOOD, "annual_income": 28000, "loan_amount": 20000, "inq_last_6mths": 4, "revol_util": 0.95,
         "emp_length_years": None, "purpose": "small_business", "lc_sub_grade": "D4", "interest_rate": 0.19,
         "credit_history_months": 40}


def test_root_redirects_to_docs():
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 307 and r.headers["location"] == "/docs"


def test_health_and_model():
    assert client.get("/health").json()["status"] == "ok"
    m = client.get("/model").json()
    assert len(m["features"]) >= 5 and m["policy"]["cost_per_pound"] > 0


def test_good_application_is_approved_without_reasons():
    r = client.post("/decision", json=GOOD).json()
    assert r["decision"] == "approve"
    assert r["reasons"] == []
    assert r["score"] == pytest.approx(sum(r["points_by_feature"].values()), abs=0.2)


def test_risky_application_is_declined_with_reasons():
    r = client.post("/decision", json=RISKY).json()
    assert r["decision"] == "decline"
    assert r["probability_of_default"] > 0.3
    assert any(x["feature"] == "revol_util" for x in r["reasons"])


def test_safe_but_underpriced_gets_a_pricing_reason_not_a_risk_reason():
    r = client.post("/decision", json={**GOOD, "lc_sub_grade": "A1", "interest_rate": 0.06}).json()
    assert r["decision"] == "decline"
    assert [x["feature"] for x in r["reasons"]] == ["interest_rate"]
    assert r["min_interest_rate_to_approve"] > 0.06
    # and at the minimum rate (+ a little) it is approved
    again = client.post("/decision", json={**GOOD, "lc_sub_grade": "A1",
                                           "interest_rate": r["min_interest_rate_to_approve"] + 0.001}).json()
    assert again["decision"] == "approve"


def test_invalid_input_is_rejected():
    assert client.post("/decision", json={**GOOD, "lc_sub_grade": "Z9"}).status_code == 422
    assert client.post("/decision", json={**GOOD, "annual_income": -5}).status_code == 422


def test_monitoring_flags_a_shifted_population():
    recent_scores.clear()
    assert client.get("/monitoring").json()["status"] == "insufficient_data"
    for _ in range(250):  # every applicant identical: nothing like the development population
        client.post("/decision", json=RISKY)
    m = client.get("/monitoring").json()
    assert m["status"] == "shifted" and m["score_psi"] > 0.25
