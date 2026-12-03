"""From risk to decisions, valued with what the loans actually returned.

Decision rule: approve when the expected return on each £ lent covers the cost of lending it:
    E[return] = (1 - PD) * return_if_repaid(interest rate) + PD * return_if_charged_off  >  cost
return_if_repaid is a straight line in the interest rate, and return_if_charged_off is the average,
both estimated on the development loans. Cost stands for funding, servicing and capital per £ lent
over the loan's life; the data does not contain it, so results are shown for a range.

Every policy is scored on the 2013 loans with their real outcomes: net return = total received minus
amount lent, minus cost x amount lent. LendingClub made all of these loans, so the outcome of every
loan a policy would approve is known; that is what makes this comparison possible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ReturnModel:
    repaid_intercept: float
    repaid_slope: float
    charged_off: float

    @classmethod
    def fit(cls, dev: pd.DataFrame) -> ReturnModel:
        good = dev[dev["is_bad"] == 0]
        slope, intercept = np.polyfit(good["lc_interest_rate"], good["net_return_rate"], 1)
        return cls(float(intercept), float(slope), float(dev.loc[dev["is_bad"] == 1, "net_return_rate"].mean()))

    def expected(self, pd_bad, interest_rate) -> np.ndarray:
        repaid = self.repaid_intercept + self.repaid_slope * np.asarray(interest_rate, float)
        p = np.asarray(pd_bad, float)
        return (1 - p) * repaid + p * self.charged_off


def realised(df: pd.DataFrame, approve, cost: float) -> dict:
    a = np.asarray(approve, bool)
    profit = df["net_return"].to_numpy() - cost * df["funded_amount"].to_numpy()
    return {
        "approval_rate": a.mean(),
        "bad_rate_approved": df["is_bad"].to_numpy()[a].mean() if a.any() else np.nan,
        "profit": profit[a].sum(),
        "profit_vs_approve_all": profit[a].sum() - profit.sum(),
    }


def policy_by_cost(df: pd.DataFrame, policies: dict[str, np.ndarray], rm: ReturnModel, costs) -> pd.DataFrame:
    """policies: name -> PD for every loan. Approve when expected return > cost."""
    rows = []
    for cost in costs:
        rows.append({"cost": cost, "policy": "approve_all", **realised(df, np.ones(len(df), bool), cost)})
        for name, pd_bad in policies.items():
            approve = rm.expected(pd_bad, df["lc_interest_rate"]) > cost
            rows.append({"cost": cost, "policy": name, **realised(df, approve, cost)})
    return pd.DataFrame(rows)


def decline_worst(df: pd.DataFrame, rankings: dict[str, np.ndarray], shares) -> pd.DataFrame:
    """Decline the riskiest share of loans by each ranking (higher = riskier), at zero cost."""
    rows = []
    for share in shares:
        for name, risk in rankings.items():
            r = pd.Series(np.asarray(risk, float)).rank(method="first").to_numpy()
            approve = r <= (1 - share) * len(r)
            rows.append({"declined_share": share, "ranking": name, **realised(df, approve, 0.0)})
    return pd.DataFrame(rows)


def swap_sets(df: pd.DataFrame, champion_approve, challenger_approve, cost: float) -> pd.DataFrame:
    """Who each policy treats differently: the loans that decide which one is better."""
    c, h = np.asarray(champion_approve, bool), np.asarray(challenger_approve, bool)
    profit = df["net_return"].to_numpy() - cost * df["funded_amount"].to_numpy()
    groups = {"both approve": c & h, "swap-in (challenger only)": ~c & h,
              "swap-out (champion only)": c & ~h, "both decline": ~c & ~h}
    rows = []
    for name, m in groups.items():
        rows.append({"group": name, "loans": int(m.sum()),
                     "bad_rate": df["is_bad"].to_numpy()[m].mean() if m.any() else np.nan,
                     "profit": profit[m].sum(),
                     "profit_per_loan": profit[m].mean() if m.any() else np.nan})
    return pd.DataFrame(rows)
