"""The decision for one application, from the JSON model artefact (no training libraries needed).

    PD               from LendingClub sub-grade + scorecard score (the challenger)
    expected return  (1 - PD) * return if repaid at the offered rate + PD * return if charged off
    decision         approve if expected return > cost + refer band, decline if < cost - refer band,
                     refer to an underwriter in between
Every decision comes with the scorecard's main reasons (the features that cost the applicant most points)
and the lowest interest rate at which the loan would be approved, because many declines at a high
cost of funds are safe loans priced too low rather than risky ones.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .challenger import prob_from_dict
from .scorecard import Scorecard

MODEL_PATH = Path(__file__).resolve().parents[2] / "artefacts" / "model.json"


@dataclass
class DecisionEngine:
    scorecard: Scorecard
    meta: dict

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> DecisionEngine:
        sc, meta = Scorecard.from_json(path)
        return cls(sc, meta)

    @property
    def cost(self) -> float:
        return self.meta["policy"]["cost_per_pound"]

    def decide(self, application: dict) -> dict:
        row = pd.DataFrame([application])
        if "loan_to_income" not in row or pd.isna(row.loc[0, "loan_to_income"]):
            inc = row.loc[0, "annual_income"]
            row["loan_to_income"] = row.loc[0, "loan_amount"] / inc if inc else np.nan
        pts = self.scorecard.feature_points(row).iloc[0]
        score = float(pts.sum())
        pd_bad = prob_from_dict(self.meta["challenger"], application["lc_sub_grade"], score)

        rm = self.meta["return_model"]
        rate = float(application["interest_rate"])
        repaid = rm["repaid_intercept"] + rm["repaid_slope"] * rate
        expected = (1 - pd_bad) * repaid + pd_bad * rm["charged_off"]
        band = self.meta["policy"]["refer_band"]
        if expected > self.cost + band:
            decision = "approve"
        elif expected < self.cost - band:
            decision = "decline"
        else:
            decision = "refer"
        # rate at which expected return just covers cost + band (approval threshold)
        needed_repaid = (self.cost + band - pd_bad * rm["charged_off"]) / (1 - pd_bad)
        min_rate = float((needed_repaid - rm["repaid_intercept"]) / rm["repaid_slope"])
        max_rate = self.meta["policy"]["max_interest_rate"]
        approvable = min_rate <= max_rate

        # Reasons must be the real ones. A low-risk applicant declined because the offered rate does not
        # cover lending costs gets a pricing reason, not a list of their "weakest" characteristics.
        if decision == "approve":
            reasons = []
        elif pd_bad <= self.meta["policy"]["average_pd"]:
            reasons = [{"feature": "interest_rate", "reason":
                        f"Offered rate {rate:.2%} is below the {min_rate:.2%} needed to cover lending costs"}]
        else:
            reasons = self.scorecard.reasons(row)
            if not approvable:
                reasons.append({"feature": "interest_rate",
                                "reason": f"Risk too high to approve at any rate up to {max_rate:.0%}"})
        return {
            "decision": decision,
            "score": round(score, 1),
            "probability_of_default": round(pd_bad, 4),
            "expected_return_per_pound": round(float(expected), 4),
            "cost_per_pound": self.cost,
            "min_interest_rate_to_approve": round(min_rate, 4) if approvable else None,
            "reasons": reasons,
            "points_by_feature": {f: round(float(v), 1) for f, v in pts.items()},
            "model_version": self.meta.get("version"),
        }
