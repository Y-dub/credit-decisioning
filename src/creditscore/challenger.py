"""Models compared with the scorecard.

  lightgbm         gradient boosting on the same application features: how much accuracy the
                   scorecard's simplicity costs
  grade_only       LendingClub's sub-grade on its own (the champion's risk view), as a calibrated PD
  grade_and_score  sub-grade plus the scorecard score: does our score add anything to the grade?
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .features import CATEGORICAL, FEATURES

SUB_GRADES = [f"{g}{i}" for g in "ABCDEFG" for i in range(1, 6)]


class LightGBMModel:
    def fit(self, df: pd.DataFrame, y) -> LightGBMModel:
        import lightgbm as lgb

        self.categories = {c: sorted(df[c].dropna().astype(str).unique()) for c in CATEGORICAL}
        self.model = lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=200,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1,
        ).fit(self._x(df), y)
        return self

    def _x(self, df: pd.DataFrame) -> pd.DataFrame:
        x = df[FEATURES].copy()
        for c in CATEGORICAL:
            v = x[c].astype(str).where(x[c].astype(str).isin(self.categories[c]))
            x[c] = pd.Categorical(v, categories=self.categories[c])
        return x

    def prob_bad(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self._x(df))[:, 1]


def _grade_dummies(df: pd.DataFrame) -> pd.DataFrame:
    return pd.get_dummies(df["lc_sub_grade"].astype(str)).reindex(columns=SUB_GRADES, fill_value=0).astype(float)


class GradeModel:
    """PD from sub-grade, optionally plus the scorecard score (in units of 20 points = one PDO)."""

    def __init__(self, use_score: bool):
        self.use_score = use_score

    def _x(self, df: pd.DataFrame, score: pd.Series | None) -> pd.DataFrame:
        x = _grade_dummies(df)
        if self.use_score:
            x.insert(0, "score_pdo", np.asarray(score, float) / 20.0)
        return x

    def fit(self, df: pd.DataFrame, y, score: pd.Series | None = None) -> GradeModel:
        self.lr = LogisticRegression(max_iter=3000).fit(self._x(df, score), y)
        return self

    def prob_bad(self, df: pd.DataFrame, score: pd.Series | None = None) -> np.ndarray:
        return self.lr.predict_proba(self._x(df, score))[:, 1]

    def to_dict(self) -> dict:
        cols = (["score_pdo"] if self.use_score else []) + SUB_GRADES
        return {"use_score": self.use_score, "intercept": float(self.lr.intercept_[0]),
                "coefs": dict(zip(cols, map(float, self.lr.coef_[0]), strict=True))}


def prob_from_dict(d: dict, sub_grade: str, score: float | None) -> float:
    """Score one applicant from GradeModel.to_dict() output (used by the API, no sklearn needed)."""
    z = d["intercept"] + d["coefs"].get(sub_grade, 0.0)
    if d["use_score"]:
        z += d["coefs"]["score_pdo"] * score / 20.0
    return float(1 / (1 + np.exp(-z)))
