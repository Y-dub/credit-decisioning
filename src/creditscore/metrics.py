"""Standard credit-risk metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def gini(y, score_risk) -> float:
    """Gini = 2*AUC - 1, with higher score_risk meaning higher risk of default."""
    return 2 * roc_auc_score(y, score_risk) - 1


def ks(y, score_risk) -> float:
    """Kolmogorov-Smirnov: largest gap between the cumulative score distributions of bads and goods."""
    y = np.asarray(y)
    s = np.asarray(score_risk, float)
    order = np.argsort(-s, kind="stable")
    yb = y[order]
    cum_bad = np.cumsum(yb) / yb.sum()
    cum_good = np.cumsum(1 - yb) / (1 - yb).sum()
    return float(np.max(np.abs(cum_bad - cum_good)))


def psi(expected, actual, bins: int = 10, edges: np.ndarray | None = None) -> float:
    """Population stability index of `actual` against `expected`, on `expected`'s decile edges."""
    e = np.asarray(expected, float)
    a = np.asarray(actual, float)
    if edges is None:
        edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)[1:-1]))
    pe = np.bincount(np.searchsorted(edges, e, side="right"), minlength=len(edges) + 1) / len(e)
    pa = np.bincount(np.searchsorted(edges, a, side="right"), minlength=len(edges) + 1) / len(a)
    pe = np.clip(pe, 1e-6, None)
    pa = np.clip(pa, 1e-6, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def calibration_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p, float)})
    d["band"] = pd.qcut(d["p"].rank(method="first"), n_bins, labels=range(1, n_bins + 1))
    return d.groupby("band", observed=True).agg(loans=("y", "size"), predicted_bad_rate=("p", "mean"),
                                                 actual_bad_rate=("y", "mean")).reset_index()
