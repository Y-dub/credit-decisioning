"""Outcomes by customer group.

The data has no protected characteristics (age, sex, ethnicity, disability), so a fairness test in the
Equality Act sense is not possible here. What can be checked, and what a Consumer Duty outcomes review
would also ask, is whether the model is *equally accurate* for different groups (predicted vs actual bad
rate) and how approval rates differ. Location is excluded from the model because it can stand in for
protected characteristics; region is reported here to check the model does not recreate it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REGION = {  # US Census Bureau regions
    **dict.fromkeys(["CT", "ME", "MA", "NH", "RI", "VT", "NJ", "NY", "PA"], "Northeast"),
    **dict.fromkeys(["IL", "IN", "MI", "OH", "WI", "IA", "KS", "MN", "MO", "NE", "ND", "SD"], "Midwest"),
    **dict.fromkeys(["DE", "FL", "GA", "MD", "NC", "SC", "VA", "DC", "WV", "AL", "KY", "MS", "TN", "AR",
                     "LA", "OK", "TX"], "South"),
    **dict.fromkeys(["AZ", "CO", "ID", "MT", "NV", "NM", "UT", "WY", "AK", "CA", "HI", "OR", "WA"], "West"),
}


def group_columns(df: pd.DataFrame) -> pd.DataFrame:
    inc = pd.cut(df["annual_income"], [0, 40_000, 60_000, 90_000, np.inf],
                 labels=["< 40k", "40-60k", "60-90k", "90k+"], right=False)
    emp = pd.cut(df["emp_length_years"].fillna(-1), [-2, -0.5, 1.5, 5.5, 11],
                 labels=["Not given", "0-1 years", "2-5 years", "6+ years"])
    return pd.DataFrame({
        "Income band": inc.astype(str),
        "Home ownership": df["home_ownership"].where(df["home_ownership"].isin(["RENT", "MORTGAGE", "OWN"]),
                                                     "OTHER"),
        "Employment length": emp.astype(str),
        "Region": df["addr_state"].map(REGION).fillna("Other"),
    }, index=df.index)


def outcomes(df: pd.DataFrame, pd_bad, approve) -> pd.DataFrame:
    g = group_columns(df)
    d = pd.DataFrame({"pd": np.asarray(pd_bad, float), "bad": df["is_bad"].to_numpy(),
                      "approve": np.asarray(approve, bool)}, index=df.index)
    rows = []
    for col in g.columns:
        for level, idx in d.groupby(g[col]).groups.items():
            x = d.loc[idx]
            rows.append({"dimension": col, "group": level, "loans": len(x),
                         "approval_rate": x["approve"].mean(),
                         "predicted_bad_rate": x["pd"].mean(), "actual_bad_rate": x["bad"].mean(),
                         "calibration_ratio": x["pd"].mean() / x["bad"].mean()})
    return pd.DataFrame(rows)
