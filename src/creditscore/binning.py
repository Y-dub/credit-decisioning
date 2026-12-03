"""Weight-of-evidence (WoE) binning.

For each feature, bins are chosen on the development sample, then every value is replaced by its bin's
WoE = ln(share of goods in the bin / share of bads in the bin). Positive WoE = lower risk than average.

Numeric features: start from quantile cut points, then merge neighbouring bins until (a) every bin
holds at least `min_bin_share` of the sample and (b) the bad rate moves in one direction across bins
(monotonic), so the scorecard never says "more debt is safer, then riskier, then safer".
Missing values get their own bin, because "no delinquency on file" is information, not noise.
Categorical features: one bin per level; levels smaller than `min_bin_share` are pooled into "Other".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
import pandas as pd

SMOOTH = 0.5  # added to good and bad counts so an all-good bin does not get infinite WoE
MISSING = "Missing"
OTHER = "Other"


@dataclass
class FeatureBins:
    name: str
    kind: str                       # "numeric" or "categorical"
    edges: list[float] = field(default_factory=list)       # numeric: inner cut points
    levels: dict[str, str] = field(default_factory=dict)   # categorical: level -> bin label
    woe: dict[str, float] = field(default_factory=dict)    # bin label -> WoE
    table: pd.DataFrame | None = None
    iv: float = 0.0

    # ----------------------------------------------------------------- assigning bins
    def labels(self, x: pd.Series) -> pd.Series:
        if self.kind == "numeric":
            v = pd.to_numeric(x, errors="coerce")
            idx = np.searchsorted(np.asarray(self.edges), v.to_numpy(float), side="right")
            names = np.array(self.bin_names())
            out = pd.Series(names[idx], index=x.index, dtype=object)
            out[v.isna()] = MISSING
            return out
        s = x.astype("string").fillna(MISSING)
        return s.map(lambda lv: self.levels.get(lv, OTHER if lv != MISSING else MISSING)).astype(object)

    def bin_names(self) -> list[str]:
        e = [-np.inf, *self.edges, np.inf]
        return [_fmt_range(lo, hi) for lo, hi in pairwise(e)]

    def transform(self, x: pd.Series) -> pd.Series:
        # Unseen bins (e.g. a missing value never seen in development) score as average risk: WoE 0.
        return self.labels(x).map(self.woe).fillna(0.0).astype(float)

    def to_dict(self) -> dict:
        return {"name": self.name, "kind": self.kind, "edges": self.edges, "levels": self.levels,
                "woe": self.woe, "iv": self.iv}

    @classmethod
    def from_dict(cls, d: dict) -> FeatureBins:
        return cls(name=d["name"], kind=d["kind"], edges=list(d["edges"]), levels=dict(d["levels"]),
                   woe=dict(d["woe"]), iv=float(d["iv"]))


def _fmt_range(lo: float, hi: float) -> str:
    def f(v: float) -> str:
        return f"{v:,.4g}"
    if np.isinf(lo):
        return f"< {f(hi)}"
    if np.isinf(hi):
        return f">= {f(lo)}"
    return f"[{f(lo)}, {f(hi)})"


def woe_table(labels: pd.Series, y: pd.Series) -> pd.DataFrame:
    t = pd.DataFrame({"bin": labels.to_numpy(), "bad": np.asarray(y)}).groupby("bin", sort=False)["bad"].agg(
        ["size", "sum"])
    t.columns = ["count", "bads"]
    t["goods"] = t["count"] - t["bads"]
    g = (t["goods"] + SMOOTH) / (t["goods"].sum() + SMOOTH * len(t))
    b = (t["bads"] + SMOOTH) / (t["bads"].sum() + SMOOTH * len(t))
    t["bad_rate"] = t["bads"] / t["count"]
    t["share"] = t["count"] / t["count"].sum()
    t["woe"] = np.log(g / b)
    t["iv"] = (g - b) * t["woe"]
    return t


def _monotonic(rates: np.ndarray) -> bool:
    d = np.diff(rates)
    return bool((d >= 0).all() or (d <= 0).all())


def fit_numeric(name: str, x: pd.Series, y: pd.Series, n_start: int = 20, min_bin_share: float = 0.05
                ) -> FeatureBins:
    v = pd.to_numeric(x, errors="coerce")
    present = v.notna()
    qs = np.unique(np.nanquantile(v[present], np.linspace(0, 1, n_start + 1)[1:-1]))
    edges = list(qs)

    def stats(edges_):
        idx = np.searchsorted(np.asarray(edges_), v[present].to_numpy(float), side="right")
        grp = pd.DataFrame({"b": idx, "y": np.asarray(y)[present.to_numpy()]}).groupby("b")["y"]
        counts = grp.size().reindex(range(len(edges_) + 1), fill_value=0).to_numpy()
        bads = grp.sum().reindex(range(len(edges_) + 1), fill_value=0).to_numpy()
        return counts, bads

    total = len(v)
    # 1) merge bins that are too small, 2) merge until bad rates are monotonic
    while edges:
        counts, bads = stats(edges)
        small = np.flatnonzero(counts < min_bin_share * total)
        if small.size:
            i = int(small[0])
            # drop the edge on the side of the smaller neighbour
            if i == 0:
                edges.pop(0)
            elif i == len(counts) - 1:
                edges.pop(-1)
            else:
                edges.pop(i if counts[i + 1] < counts[i - 1] else i - 1)
            continue
        rates = bads / np.maximum(counts, 1)
        if _monotonic(rates):
            break
        # merge the adjacent pair with the closest bad rates (smallest information loss)
        j = int(np.argmin(np.abs(np.diff(rates))))
        edges.pop(j)
    fb = FeatureBins(name=name, kind="numeric", edges=[float(e) for e in edges])
    return _finish(fb, x, y)


def fit_categorical(name: str, x: pd.Series, y: pd.Series, min_bin_share: float = 0.05) -> FeatureBins:
    s = x.astype("string").fillna(MISSING)
    share = s.value_counts(normalize=True)
    levels = {lv: (lv if share[lv] >= min_bin_share else OTHER) for lv in share.index}
    fb = FeatureBins(name=name, kind="categorical", levels=levels)
    return _finish(fb, x, y)


def _finish(fb: FeatureBins, x: pd.Series, y: pd.Series) -> FeatureBins:
    t = woe_table(fb.labels(x), y)
    order = fb.bin_names() + [MISSING] if fb.kind == "numeric" else sorted(t.index, key=str)
    fb.table = t.reindex([b for b in order if b in t.index])
    fb.woe = {str(k): float(v) for k, v in fb.table["woe"].items()}
    fb.iv = float(fb.table["iv"].sum())
    return fb


def fit_all(df: pd.DataFrame, y: pd.Series, numeric: list[str], categorical: list[str], **kw
            ) -> dict[str, FeatureBins]:
    bins = {c: fit_numeric(c, df[c], y, **kw) for c in numeric}
    bins.update({c: fit_categorical(c, df[c], y, kw.get("min_bin_share", 0.05)) for c in categorical})
    return bins


def transform(df: pd.DataFrame, bins: dict[str, FeatureBins]) -> pd.DataFrame:
    return pd.DataFrame({c: b.transform(df[c]) for c, b in bins.items()}, index=df.index)
