"""Reject inference, run as an experiment whose answer can be checked.

The problem: a lender only sees outcomes for loans it approved. A model built on approved loans alone
("accepts only") learns from a population that excludes the riskiest applicants, so it may rank or
price them wrongly. Reject inference tries to fill in the missing outcomes.

The usual difficulty is that nobody can check whether it worked, because the rejects' true outcomes are
never seen. Here they can be: every loan in the data was made, so an earlier, stricter policy is
*simulated*. The outcomes of the loans it would have declined are hidden, the methods are applied, and
then every model is scored on the full, real outcomes of the following year.

Methods (Siddiqi, Credit Risk Scorecards, ch. 6; Anderson, The Credit Scoring Toolkit, ch. 10):
  accepts_only        fit on approved loans only
  hard_cutoff         score rejects with the accepts-only model; label those above a PD cut-off bad
  fuzzy_augmentation  add each reject twice, as bad with weight PD and as good with weight 1 - PD
  parceling           within each score band, label rejects bad at the band's accepted bad rate times
                      an uplift factor (rejects are assumed riskier than accepts with the same score)
  full_information    fit on everyone with true outcomes: the ceiling, not available in real life
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .binning import fit_all, transform
from .features import CATEGORICAL, NUMERIC
from .scorecard import Scorecard, select_features


def _fit(df, y, bins, min_iv, weight=None) -> Scorecard:
    feats = select_features(bins, transform(df, bins), min_iv=min_iv)
    return Scorecard(feats, bins).fit(df, y, sample_weight=weight)


def run(dev: pd.DataFrame, declined: pd.Series, min_iv: float = 0.01, parcel_uplift: float = 2.0,
        hard_cutoff_quantile: float = 0.5, seed: int = 0) -> dict[str, Scorecard]:
    """dev: development loans with is_bad; declined: True for loans the old policy would have declined."""
    acc = dev[~declined]
    rej = dev[declined]
    rng = np.random.default_rng(seed)

    # Bins are fitted on accepts in every method: in real life they are the only rows with outcomes.
    bins = fit_all(acc, acc["is_bad"], NUMERIC, CATEGORICAL)
    models = {"accepts_only": _fit(acc, acc["is_bad"], bins, min_iv)}
    kgb = models["accepts_only"]
    pd_rej = kgb.prob_bad(kgb.score(rej))

    # hard cut-off: rejects with PD above the median reject PD are called bad
    cut = np.quantile(pd_rej, hard_cutoff_quantile)
    hard_y = (pd_rej > cut).astype(int)
    both = pd.concat([acc, rej])
    models["hard_cutoff"] = _fit(both, np.r_[acc["is_bad"].to_numpy(), hard_y], bins, min_iv)

    # fuzzy augmentation
    fuzzy = pd.concat([acc, rej, rej])
    fy = np.r_[acc["is_bad"].to_numpy(), np.ones(len(rej)), np.zeros(len(rej))]
    fw = np.r_[np.ones(len(acc)), pd_rej, 1 - pd_rej]
    models["fuzzy_augmentation"] = _fit(fuzzy, fy, bins, min_iv, weight=fw)

    # parceling by accepts-only score decile
    acc_score = kgb.score(acc)
    edges = np.quantile(acc_score, np.linspace(0, 1, 11)[1:-1])
    band_acc = np.searchsorted(edges, acc_score)
    band_rej = np.searchsorted(edges, kgb.score(rej))
    band_rate = pd.Series(acc["is_bad"].to_numpy()).groupby(band_acc).mean()
    p = np.clip(band_rate.reindex(band_rej).fillna(acc["is_bad"].mean()).to_numpy() * parcel_uplift, 0, 1)
    parcel_y = (rng.random(len(rej)) < p).astype(int)
    models["parceling"] = _fit(both, np.r_[acc["is_bad"].to_numpy(), parcel_y], bins, min_iv)

    # ceiling: what full information would have given (bins refitted on everyone)
    all_bins = fit_all(dev, dev["is_bad"], NUMERIC, CATEGORICAL)
    models["full_information"] = _fit(dev, dev["is_bad"], all_bins, min_iv)
    return models
