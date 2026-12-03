"""Credit decision API.

    uvicorn creditscore.api.app:app --app-dir src --port 8080

GET  /              redirects to /docs (interactive documentation)
POST /decision      one application -> approve / refer / decline, PD, reasons, minimum rate to approve
GET  /monitoring    score and input stability of recent applications against the development sample
GET  /model         what the model is, how it was trained and tested
GET  /health
"""

from __future__ import annotations

import os
from collections import deque
from typing import Literal

import numpy as np
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from ..decision import MODEL_PATH, DecisionEngine
from ..metrics import psi

engine = DecisionEngine.load(os.environ.get("MODEL_PATH", MODEL_PATH))
WINDOW = int(os.environ.get("MONITORING_WINDOW", "5000"))
recent_scores: deque[float] = deque(maxlen=WINDOW)
recent_bins: dict[str, deque[str]] = {f: deque(maxlen=WINDOW) for f in engine.scorecard.features}

app = FastAPI(title="Credit decision API", version=str(engine.meta.get("version")))

SubGrade = Literal[tuple(f"{g}{i}" for g in "ABCDEFG" for i in range(1, 6))]  # type: ignore[valid-type]


class Application(BaseModel):
    loan_amount: float = Field(gt=0, le=40_000, examples=[12_000])
    annual_income: float = Field(gt=0, examples=[52_000])
    emp_length_years: int | None = Field(default=None, ge=0, le=10, description="null if not given")
    home_ownership: Literal["RENT", "MORTGAGE", "OWN", "OTHER", "NONE"] = "RENT"
    verification_status: Literal["Verified", "Source Verified", "Not Verified"] = "Verified"
    purpose: str = Field(default="debt_consolidation", examples=["debt_consolidation", "credit_card"])
    dti: float = Field(ge=0, le=100, description="debt payments / income, %", examples=[18.5])
    delinq_2yrs: int = Field(default=0, ge=0)
    inq_last_6mths: int = Field(default=0, ge=0)
    credit_history_months: int = Field(ge=0, examples=[150])
    mths_since_last_delinq: int | None = Field(default=None, ge=0, description="null if never")
    open_acc: int = Field(default=8, ge=0)
    pub_rec: int = Field(default=0, ge=0)
    pub_rec_bankruptcies: int = Field(default=0, ge=0)
    revol_bal: float = Field(default=10_000, ge=0)
    revol_util: float | None = Field(default=None, ge=0, le=2, description="0-1; null if no revolving credit")
    total_acc: int = Field(default=20, ge=0)
    lc_sub_grade: SubGrade = Field(examples=["B3"])  # type: ignore[valid-type]
    interest_rate: float = Field(gt=0, lt=0.4, description="offered annual rate, e.g. 0.12", examples=[0.12])


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """The bare URL opens the interactive docs instead of a 404."""
    return RedirectResponse("/docs")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_version": engine.meta.get("version")}


@app.get("/model")
def model() -> dict:
    m = engine.meta
    return {"version": m.get("version"), "trained_on": m.get("trained_on"), "features": m["features"],
            "policy": m["policy"], "test_metrics": m.get("test_metrics"),
            "scaling": m["scaling"]}


@app.post("/decision")
def decision(app_: Application) -> dict:
    data = app_.model_dump()
    result = engine.decide(data)
    recent_scores.append(result["score"])
    row = __import__("pandas").DataFrame([data])
    for f in engine.scorecard.features:
        recent_bins[f].append(str(engine.scorecard.bins[f].labels(row[f]).iloc[0]) if f in row else "Missing")
    return result


@app.get("/monitoring")
def monitoring(min_applications: int = 200) -> dict:
    """PSI of recent scores and inputs against the development sample.

    PSI < 0.1 stable, 0.1-0.25 investigate, > 0.25 the population has shifted: review the model.
    """
    n = len(recent_scores)
    if n < min_applications:
        return {"status": "insufficient_data", "applications": n, "needed": min_applications}
    ref = engine.meta["monitoring_reference"]
    edges = np.asarray(ref["score_edges"])
    expected = np.full(len(edges) + 1, 1 / (len(edges) + 1))  # deciles of the development scores
    actual = np.bincount(np.searchsorted(edges, np.asarray(recent_scores), side="right"),
                         minlength=len(edges) + 1) / n
    e, a = np.clip(expected, 1e-6, None), np.clip(actual, 1e-6, None)
    score_psi = float(np.sum((a - e) * np.log(a / e)))
    features = {}
    for f, shares in ref["feature_bin_shares"].items():
        labels = list(shares)
        exp = np.array([shares[b] for b in labels])
        counts = {b: 0 for b in labels}
        for b in recent_bins[f]:
            if b in counts:
                counts[b] += 1
        act = np.array([counts[b] for b in labels]) / max(n, 1)
        ex, ac = np.clip(exp, 1e-6, None), np.clip(act, 1e-6, None)
        features[f] = round(float(np.sum((ac - ex) * np.log(ac / ex))), 4)
    worst = max(score_psi, *features.values())
    status = "stable" if worst < 0.1 else ("investigate" if worst < 0.25 else "shifted")
    return {"status": status, "applications": n, "score_psi": round(score_psi, 4), "feature_psi": features}


_ = psi  # the same PSI definition is used offline in metrics.psi
