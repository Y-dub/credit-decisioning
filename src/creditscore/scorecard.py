"""Logistic regression on WoE features, scaled to points.

Scaling: a score of BASE_SCORE means odds (good:bad) of BASE_ODDS, and every PDO points doubles the odds.
The score is the sum of a base and one points value per feature (from that feature's bin), so each
applicant's score can be explained line by line, and the features that cost the most points become the
reason codes given with a decline.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .binning import FeatureBins, transform
from .features import LABELS

BASE_SCORE, BASE_ODDS, PDO = 600.0, 50.0, 20.0
FACTOR = PDO / np.log(2)
OFFSET = BASE_SCORE - FACTOR * np.log(BASE_ODDS)


def select_features(bins: dict[str, FeatureBins], woe_dev: pd.DataFrame, min_iv: float = 0.02,
                    max_corr: float = 0.6) -> list[str]:
    """Keep features with IV >= min_iv; of any pair correlated above max_corr, keep the higher IV."""
    ranked = sorted((c for c in bins if bins[c].iv >= min_iv), key=lambda c: -bins[c].iv)
    keep: list[str] = []
    corr = woe_dev[ranked].corr().abs()
    for c in ranked:
        if all(corr.loc[c, k] <= max_corr for k in keep):
            keep.append(c)
    return keep


@dataclass
class Scorecard:
    features: list[str]
    bins: dict[str, FeatureBins]
    intercept: float = 0.0
    coefs: dict[str, float] = field(default_factory=dict)
    points: dict[str, dict[str, float]] = field(default_factory=dict)  # feature -> bin -> points

    def fit(self, df: pd.DataFrame, y, C: float = 1.0, sample_weight=None) -> Scorecard:
        w = transform(df[self.features], {f: self.bins[f] for f in self.features})
        # model the log-odds of GOOD (y=0), so higher score = safer, as is conventional
        lr = LogisticRegression(C=C, max_iter=2000).fit(w, 1 - np.asarray(y), sample_weight=sample_weight)
        self.intercept = float(lr.intercept_[0])
        self.coefs = dict(zip(self.features, map(float, lr.coef_[0]), strict=True))
        n = len(self.features)
        for f in self.features:
            self.points[f] = {b: FACTOR * (self.coefs[f] * woe + self.intercept / n) + OFFSET / n
                              for b, woe in self.bins[f].woe.items()}
        return self

    # --------------------------------------------------------------- scoring
    def feature_points(self, df: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for f in self.features:
            labels = self.bins[f].labels(df[f])
            default = FACTOR * self.intercept / len(self.features) + OFFSET / len(self.features)  # WoE 0
            out[f] = labels.map(self.points[f]).fillna(default).astype(float)
        return pd.DataFrame(out, index=df.index)

    def score(self, df: pd.DataFrame) -> pd.Series:
        return self.feature_points(df).sum(axis=1)

    @staticmethod
    def prob_bad(score) -> np.ndarray:
        log_odds_good = (np.asarray(score, float) - OFFSET) / FACTOR
        return 1 / (1 + np.exp(log_odds_good))

    def reasons(self, row: pd.DataFrame, k: int = 3) -> list[dict]:
        """The k features where this applicant lost the most points against the best bin."""
        pts = self.feature_points(row).iloc[0]
        gaps = {f: max(self.points[f].values()) - pts[f] for f in self.features}
        top = sorted(gaps, key=lambda f: -gaps[f])[:k]
        return [{"feature": f, "reason": LABELS.get(f, f), "points_below_best": round(gaps[f], 1)}
                for f in top if gaps[f] > 0.5]

    def table(self) -> pd.DataFrame:
        rows = []
        for f in self.features:
            t = self.bins[f].table
            for b, p in self.points[f].items():
                rows.append({"feature": f, "bin": b, "points": round(p, 1),
                             "share_of_dev": round(float(t.loc[b, "share"]), 4) if b in t.index else None,
                             "bad_rate_dev": round(float(t.loc[b, "bad_rate"]), 4) if b in t.index else None,
                             "woe": round(self.bins[f].woe[b], 4)})
        return pd.DataFrame(rows)

    # --------------------------------------------------------------- persistence (JSON, not pickle)
    def to_json(self, path: Path, extra: dict | None = None) -> None:
        payload = {"scaling": {"base_score": BASE_SCORE, "base_odds": BASE_ODDS, "pdo": PDO},
                   "features": self.features, "intercept": self.intercept, "coefs": self.coefs,
                   "points": self.points, "bins": {f: self.bins[f].to_dict() for f in self.features},
                   **(extra or {})}
        path.write_text(json.dumps(payload, indent=1))

    @classmethod
    def from_json(cls, path: Path) -> tuple[Scorecard, dict]:
        d = json.loads(path.read_text())
        sc = cls(features=d["features"], bins={f: FeatureBins.from_dict(b) for f, b in d["bins"].items()},
                 intercept=d["intercept"], coefs=d["coefs"], points=d["points"])
        return sc, d
