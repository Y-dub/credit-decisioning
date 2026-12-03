"""Build everything after `dbt build`: scorecard, challengers, reject inference experiment, strategy,
group outcomes, charts, and the model artefact the decision API serves.

    python run_pipeline.py              # reads data/credit.duckdb
    python run_pipeline.py --no-charts
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from creditscore import groups, reject_inference, strategy
from creditscore.binning import fit_all, fit_categorical, transform
from creditscore.challenger import GradeModel, LightGBMModel
from creditscore.features import CATEGORICAL, NUMERIC
from creditscore.metrics import calibration_table, gini, ks, psi
from creditscore.scorecard import Scorecard, select_features

DB = Path(os.environ.get("CREDIT_DUCKDB_PATH", ROOT / "data" / "credit.duckdb"))
MIN_IV = 0.01            # chosen on the validation sample (0.005 / 0.01 / 0.02 compared)
OLD_POLICY_DECLINES = ["D", "E", "F", "G"]   # the simulated earlier policy for the reject inference test
COSTS = [0.0, 0.02, 0.04, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12]
POLICY_COST = 0.10       # cost per £ lent used by the deployed policy (an assumption: see README)
REFER_BAND = 0.01        # expected return within 1 point of the cost -> refer to an underwriter


def load(db: Path) -> dict[str, pd.DataFrame]:
    con = duckdb.connect(str(db), read_only=True)
    d = con.execute("select * from fct_model_sample where sample <> 'excluded'").df()
    con.close()
    return {s: d[d["sample"] == s].reset_index(drop=True) for s in ["development", "validation", "test"]}


def sub_grade_rank(df: pd.DataFrame) -> np.ndarray:
    sg = df["lc_sub_grade"].astype(str)
    return (sg.str[0].map({g: i for i, g in enumerate("ABCDEFG")}) * 5 + sg.str[1].astype(int)).to_numpy(float)


def run(db: Path = DB, out: Path | None = ROOT, charts: bool = True, quiet: bool = False) -> dict:
    say = (lambda *a: None) if quiet else print
    s = load(db)
    dev, val, test = s["development"], s["validation"], s["test"]
    r: dict[str, pd.DataFrame] = {}

    # ---------------------------------------------------------------- 1. scorecard
    bins = fit_all(dev, dev["is_bad"], NUMERIC, CATEGORICAL)
    r["iv"] = pd.DataFrame([{"feature": f, "iv": b.iv, "bins": len(b.woe)} for f, b in bins.items()]) \
        .sort_values("iv", ascending=False)
    feats = select_features(bins, transform(dev, bins), min_iv=MIN_IV)
    sc = Scorecard(feats, bins).fit(dev, dev["is_bad"])
    r["scorecard"] = sc.table()
    score = {k: sc.score(v) for k, v in s.items()}

    # ---------------------------------------------------------------- 2. challengers
    gbm = LightGBMModel().fit(dev, dev["is_bad"])
    grade = GradeModel(use_score=False).fit(dev, dev["is_bad"])
    combo = GradeModel(use_score=True).fit(dev, dev["is_bad"], score["development"])
    risk = {  # higher = riskier, on each sample
        k: {
            "Scorecard (10 application features)": -score[k],
            "LightGBM (same features)": gbm.prob_bad(v),
            "LendingClub sub-grade (champion)": sub_grade_rank(v),
            "Sub-grade + scorecard (challenger)": combo.prob_bad(v, score[k]),
        }
        for k, v in s.items()
    }
    rows = []
    for name in risk["test"]:
        rows.append({"model": name,
                     "gini_validation": gini(val["is_bad"], risk["validation"][name]),
                     "gini_test": gini(test["is_bad"], risk["test"][name]),
                     "ks_test": ks(test["is_bad"], risk["test"][name])})
    r["model_comparison"] = pd.DataFrame(rows)
    r["within_grade"] = pd.DataFrame([
        {"lc_grade": g, "loans": len(x), "bad_rate": x["is_bad"].mean(),
         "gini_scorecard": gini(x["is_bad"], -score["test"][x.index]),
         "gini_sub_grade": gini(x["is_bad"], sub_grade_rank(x))}
        for g, x in test.groupby("lc_grade") if len(x) >= 500
    ])
    r["calibration_test"] = calibration_table(test["is_bad"], combo.prob_bad(test, score["test"]))
    r["stability"] = pd.DataFrame([{
        "psi_score_dev_to_validation": psi(score["development"], score["validation"]),
        "psi_score_dev_to_test": psi(score["development"], score["test"]),
        "scorecard_mean_pd_test": sc.prob_bad(score["test"]).mean(),
        "challenger_mean_pd_test": combo.prob_bad(test, score["test"]).mean(),
        "actual_bad_rate_test": test["is_bad"].mean(),
    }])

    # location excluded by policy: what does that cost?
    st = fit_categorical("addr_state", dev["addr_state"], dev["is_bad"])
    with_state = Scorecard([*feats, "addr_state"], {**bins, "addr_state": st}).fit(dev, dev["is_bad"])
    r["location_ablation"] = pd.DataFrame([{
        "gini_test_without_state": gini(test["is_bad"], -score["test"]),
        "gini_test_with_state": gini(test["is_bad"], -with_state.score(test)),
        "addr_state_iv": st.iv,
    }])

    # ---------------------------------------------------------------- 3. reject inference experiment
    declined_dev = dev["lc_grade"].isin(OLD_POLICY_DECLINES)
    region = test["lc_grade"].isin(OLD_POLICY_DECLINES).to_numpy()
    ri_models = reject_inference.run(dev, declined_dev, min_iv=MIN_IV)
    rows = []
    for name, m in ri_models.items():
        sc_t = m.score(test)
        p = m.prob_bad(sc_t)
        rows.append({"method": name, "gini_test": gini(test["is_bad"], -sc_t),
                     "gini_declined_region": gini(test["is_bad"][region], -sc_t[region]),
                     "predicted_bad_rate_declined_region": p[region].mean(),
                     "actual_bad_rate_declined_region": test["is_bad"][region].mean(),
                     "predicted_bad_rate_all": p.mean(), "actual_bad_rate_all": test["is_bad"].mean()})
    r["reject_inference"] = pd.DataFrame(rows)
    r["reject_inference_setup"] = pd.DataFrame([{
        "old_policy_declines_grades": "".join(OLD_POLICY_DECLINES),
        "dev_declined_share": declined_dev.mean(),
        "dev_bad_rate_declined": dev.loc[declined_dev, "is_bad"].mean(),
        "dev_bad_rate_accepted": dev.loc[~declined_dev, "is_bad"].mean(),
    }])

    # ---------------------------------------------------------------- 4. strategy on realised returns
    rm = strategy.ReturnModel.fit(dev)
    pd_champion = grade.prob_bad(test)
    pd_challenger = combo.prob_bad(test, score["test"])
    policies = {"champion: sub-grade PD": pd_champion, "challenger: sub-grade + scorecard PD": pd_challenger}
    r["policy_by_cost"] = strategy.policy_by_cost(test, policies, rm, COSTS)
    r["decline_worst"] = strategy.decline_worst(
        test, {"sub-grade": sub_grade_rank(test) + np.arange(len(test)) * 1e-9,
               "scorecard": -score["test"].to_numpy(),
               "sub-grade + scorecard": pd_challenger}, [0.02, 0.05, 0.10, 0.20])
    ap_champ = rm.expected(pd_champion, test["lc_interest_rate"]) > POLICY_COST
    ap_chall = rm.expected(pd_challenger, test["lc_interest_rate"]) > POLICY_COST
    r["swap_sets"] = strategy.swap_sets(test, ap_champ, ap_chall, POLICY_COST)

    # ---------------------------------------------------------------- 5. outcomes by group
    r["group_outcomes"] = groups.outcomes(test, pd_challenger, ap_chall)

    for name, t in r.items():
        say(f"\n== {name} ==")
        say(t.round(4).to_string(index=False))

    if out:
        (out / "outputs").mkdir(exist_ok=True)
        for name, t in r.items():
            t.round(6).to_csv(out / "outputs" / f"{name}.csv", index=False)
        # ------------------------------------------------------------ model artefact for the API
        dev_score = score["development"].to_numpy()
        reference = {
            "score_edges": np.quantile(dev_score, np.linspace(0, 1, 11)[1:-1]).tolist(),
            "feature_bin_shares": {f: {k: float(v) for k, v in bins[f].table["share"].items()} for f in feats},
        }
        (out / "artefacts").mkdir(exist_ok=True)
        sc.to_json(out / "artefacts" / "model.json", extra={
            "version": "2013-oot",
            "trained_on": f"LendingClub 36-month loans issued {dev['issue_date'].min():%b %Y} - "
                          f"{dev['issue_date'].max():%b %Y}",
            "challenger": combo.to_dict(),
            "return_model": rm.__dict__,
            "policy": {"cost_per_pound": POLICY_COST, "refer_band": REFER_BAND,
                       "average_pd": float(dev["is_bad"].mean()),
                       "max_interest_rate": float(dev["lc_interest_rate"].max())},
            "monitoring_reference": reference,
            "test_metrics": {"gini_scorecard": float(r["model_comparison"].iloc[0]["gini_test"]),
                             "gini_challenger": float(r["model_comparison"].iloc[3]["gini_test"])},
        })
        say(f"\nSaved outputs/*.csv and {out / 'artefacts' / 'model.json'}")
    if charts and out:
        from creditscore import charts as ch

        ch.model_comparison(r["model_comparison"], r["within_grade"], out / "figures" / "model_comparison.png")
        ch.reject_inference(r["reject_inference"], out / "figures" / "reject_inference.png")
        ch.profit_by_cost(r["policy_by_cost"], out / "figures" / "profit_by_cost.png")
        say("Saved figures/*.png")
    r["_scorecard"] = sc
    return r


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", type=Path, default=DB)
    p.add_argument("--no-charts", action="store_true")
    a = p.parse_args()
    if not a.db.exists():
        raise SystemExit(f"{a.db} not found: run `dbt build --project-dir dbt --profiles-dir dbt` first")
    run(a.db, charts=not a.no_charts)


if __name__ == "__main__":
    main()
