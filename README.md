# Credit decisioning, end to end

An application scorecard and lending policy, built and tested the way a credit-risk team would. It runs
on 175,000 real LendingClub loans with their final outcomes. Everything is tested on a later year the
models never saw.

- **dbt on DuckDB** builds the modelling data, with tests that fail if any post-loan information leaks
  into the features.
- **Weight-of-evidence scorecard:** logistic regression scaled to points, compared with LightGBM and with
  the lender's own grade as the incumbent champion.
- **Reject inference, run as an experiment whose answer can be checked.**
- **Cut-off strategy valued with what each loan actually repaid**, plus a champion/challenger swap-set
  analysis.
- **Accuracy by customer group** and a **model card**.
- **A decision API** (FastAPI, Docker, Cloud Run) that returns approve / refer / decline with genuine
  reasons, and monitors drift with PSI.

**Live API:** [credit-decision-api on Google Cloud Run](https://credit-decision-api-z5qxmpvtga-nw.a.run.app/docs).
Open **POST /decision → Try it out**, edit the example application, and press **Execute** to get a decision
with its reasons. The service scales to zero when idle, so the first request can take a few seconds.

## Results at a glance

| | |
| --- | --- |
| Scorecard Gini, 2013 (out of time) | **0.252** (LightGBM on the same features: 0.265) |
| LendingClub sub-grade (champion) | 0.298 |
| **Sub-grade + scorecard (challenger)** | **0.306** |
| Calibration, 2013 | predicted 12.7% bad vs 12.3% actual; score PSI dev → test 0.02 |
| Reject inference | no method improved ranking; all under-predicted the declined group's risk |
| Profit at 10% lending cost | challenger **+£3.5m** vs approving everyone; champion +£2.6m |

## Data

LendingClub's issued-loan history, 2007–2013. The source is the MIT-licensed package
[kuhnrl30/LendingClubData](https://github.com/kuhnrl30/LendingClubData), read without R by pyreadr.

- **Loans:** 36-month loans only, because every one of them has finished, so each outcome is known.
  175,426 loans.
- **Bad:** charged off.
- **Excluded:** loans marked "does not meet the credit policy", and 2007–08 loans (small volumes, an
  older policy).

| Sample | Issued | Loans | Bad rate | Used for |
| --- | --- | --- | --- | --- |
| Development | Jan 2009 – Jun 2012 | 42,250 | 11.8% | binning, fitting |
| Validation | Jul – Dec 2012 | 28,503 | 13.5% | choosing settings |
| **Test** | **2013** | **100,422** | **12.3%** | **every result below** |

**Three deliberate choices:**
- **LendingClub's grade, sub-grade and interest rate are never scorecard inputs.** They are the output
  of LendingClub's own model, and that model used credit-bureau data this extract does not contain. The
  sub-grade is used as the champion instead.
- **State of residence is excluded**, because location can proxy for protected characteristics.
  Including it would have added 0.0005 Gini.
- **The dbt test `no_leakage_in_features` fails the build** if a payment, recovery, status, grade or rate
  column ever reaches the feature table.

## 1. The scorecard

**Building it:**
- Each of 18 application features is binned on the development sample. Bins are merged until each holds
  at least 5% of loans and the bad rate rises or falls consistently across them; missing values get
  their own bin.
- Each bin is replaced by its weight of evidence.
- Features are kept if their information value is at least 0.01 (chosen on validation from 0.005, 0.01
  and 0.02), dropping the weaker of any highly correlated pair. That leaves 10.
- Logistic regression is scaled to points: 600 points means odds of 50:1, and every 20 points doubles
  the odds.

The full points table is in `outputs/scorecard.csv`. The strongest features are use of revolving credit
(information value 0.081), income (0.079), loan-to-income (0.043), recent credit applications (0.042)
and loan purpose (0.031).

![Model comparison](figures/model_comparison.png)

| Model (2013 test) | Gini | KS |
| --- | --- | --- |
| Scorecard, 10 application features | 0.252 | 0.182 |
| LightGBM, same features | 0.265 | 0.189 |
| LendingClub sub-grade (champion) | 0.298 | 0.219 |
| **Sub-grade + scorecard (challenger)** | **0.306** | **0.222** |

- **The scorecard alone is weaker than LendingClub's grade.** That is expected, because the grade was
  built with bureau data this model does not have.
- **But the scorecard separates good from bad loans *within* grades B to E better than the sub-grade
  does** (Gini 0.12–0.14 against 0.01–0.11). Within grade D, the sub-grade is close to useless (0.011),
  and the scorecard still reaches 0.120. So the two are complementary: combined, they beat the grade
  alone.
- **LightGBM beats the scorecard by 0.013 Gini.** That is the price of a model that can be read line by
  line and explained to a customer, and it is why the points scorecard is the one deployed.
- **The combined PD is calibrated on 2013:** 12.7% predicted against 12.3% actual, and within 1.4 points
  in every decile. Score PSI from development to test is 0.02.

## 2. Reject inference, as an experiment

A lender only learns outcomes for loans it approved. A model built on them alone learns from a
population without its riskiest applicants. Reject inference tries to fill in the missing outcomes, but
in practice no one can check whether it worked.

**Here it can be checked.** LendingClub made every loan in this data, so I *simulated* a stricter
earlier policy:
1. The old policy declines grades D–G. That is 13.8% of development loans, with a 19.5% bad rate against
   10.6% for the rest.
2. Those loans' outcomes are hidden.
3. The standard methods are applied.
4. Every model is scored on the real 2013 outcomes.

![Reject inference](figures/reject_inference.png)

| Method | Gini, all 2013 | Predicted bad rate, old-policy declines | Actual |
| --- | --- | --- | --- |
| Accepts only | **0.257** | 14.5% | 21.1% |
| Hard cut-off | 0.243 | 24.4% | 21.1% |
| Fuzzy augmentation | **0.257** | 14.5% | 21.1% |
| Parceling (bad rate ×2) | 0.246 | 17.5% | 21.1% |
| *Full information (not available in practice)* | *0.252* | *15.4%* | *21.1%* |

**What this shows:**
- **No method improved the ranking.** Hard cut-off and parceling made it worse.
- **Fuzzy augmentation reproduces the accepts-only model exactly.** This is a known result: weighting
  rejects by the model's own predictions adds no information to it.
- **The real problem is the *level*.** The accepts-only model predicts 14.5% bad for the declined group,
  whose true rate is 21.1%.
- **Even full information only reaches 15.4%.** The old policy declined on information the features do
  not contain (the bureau data behind the grade), and no method working on those features can recover
  it.
- **The methods that moved the level** did so through an assumption chosen in advance, a cut-off or an
  uplift factor. That is a judgement, not evidence.

**Recommendation:** do not use reject inference to improve ranking. If it is used, treat it as an
explicit, documented calibration adjustment. The reliable way to learn how declined applicants behave is
to approve a small random test group of them.

## 3. Cut-off strategy, valued in pounds

Every 2013 loan is valued with what it actually repaid: total received minus amount lent, minus a cost
of funding, servicing and capital per £ lent. The data does not contain that cost, so results are shown
for a range.

**Decision rule:**
- Approve when the expected return covers the cost:
  E[return] = (1 − PD) × return if repaid at the offered rate + PD × average return if charged off.
- Both returns are estimated on development loans. Repaid loans returned 1.45 × the interest rate over
  their life; charged-off loans lost 42%.

![Profit by cost](figures/profit_by_cost.png)

| Lending cost | Approve everyone | Champion (sub-grade PD) | Challenger (sub-grade + scorecard PD) |
| --- | --- | --- | --- |
| 0% | £140.1m | −£0.02m, approves 100% | −£0.11m, approves 99.9% |
| 6% | £63.8m | −£0.08m | −£1.38m |
| 8% | £38.3m | −£2.81m, approves 76% | −£2.04m, approves 78% |
| 10% | £12.9m | **+£2.56m**, approves 62% | **+£3.47m**, approves 55% |
| 12% | −£12.5m | +£13.08m | **+£16.47m** |

**Findings:**
- **At LendingClub's prices, every slice of the book was profitable before costs.** Riskier loans paid
  higher rates, enough to cover their losses. Declining the riskiest 10% by grade would have cost
  £12.3m; by the scorecard, £10.9m.
- **In this market the lever is price, not declines.**
- **Declines only pay once lending costs approach the margin**, above about 9%. From 10% upwards, the
  challenger beats the champion.
- **Between 6% and 9%, both rules lose money against approving everyone**, and the challenger is not
  consistently better. Near break-even, the expected-return estimates are not precise enough to pick out
  marginal loans.
- **At high costs, declines include safe loans that are priced too low.** An A-grade loan returning 7%
  cannot cover a 10% cost. The API therefore reports the minimum rate at which each application would be
  approved: the real answer for those loans is repricing.

**Champion/challenger swap sets** at a 10% cost:

| Group | Loans | Bad rate | Profit after cost |
| --- | --- | --- | --- |
| Both approve | 48,182 | 14.9% | £15.1m |
| **Swap-in** (only the challenger approves) | 7,078 | **7.6%** | £1.23m |
| **Swap-out** (only the champion approves) | 14,357 | **18.3%** | £0.32m |
| Both decline | 30,805 | 6.6% | −£3.79m |

The challenger approves fewer loans, but the ones it swaps in are less than half as risky as the ones it
swaps out.

**Caveat:** in a real champion/challenger test, the outcomes of swap-ins are unknown until the
challenger runs live on a random share of traffic. They are known here only because LendingClub made
every loan.

## 4. Outcomes by customer group

The data has no protected characteristics, so an Equality Act fairness test is not possible. What can be
checked is whether the model is equally *accurate* for different groups, as a Consumer Duty outcomes
review would ask. That is the ratio of predicted to actual bad rate, at the 10% policy
(`outputs/group_outcomes.csv`).

| Group | Predicted ÷ actual bad rate | Approval rate |
| --- | --- | --- |
| Income < $40k / $90k+ | 0.96 / **1.16** | 45% / 58% |
| Rent / Mortgage | 0.96 / **1.11** | 61% / 50% |
| Employment length not given | 1.00 | 24% |
| Regions | 0.97–1.07 | 52–57% |

- **The model slightly over-predicts risk for higher earners and mortgage holders**, so it is a little
  stricter with them than their outcomes justify.
- **Approval-rate gaps follow actual differences in bad rates** rather than mis-calibration.
- **Leaving location out cost almost nothing** (see Data).
- The model card lists what would need checking before real use.

## 5. Decision API

`src/creditscore/api/app.py` serves the model from `artefacts/model.json`. The model is plain JSON with
bins, points and coefficients, so the container needs no training libraries.

```bash
uvicorn creditscore.api.app:app --app-dir src --port 8080
curl -X POST localhost:8080/decision -H 'content-type: application/json' -d '{
  "loan_amount": 10000, "annual_income": 85000, "dti": 9, "credit_history_months": 220,
  "revol_util": 0.2, "lc_sub_grade": "B2", "interest_rate": 0.12}'
```

```json
{"decision": "approve", "score": 562.8, "probability_of_default": 0.0726,
 "expected_return_per_pound": 0.1237, "cost_per_pound": 0.1, "min_interest_rate_to_approve": 0.1099,
 "reasons": [], "points_by_feature": {"revol_util": 68.8, "annual_income": 59.0, "...": "..."}}
```

**Every decision includes reasons:**
- **Risk declines** name the features where the applicant lost the most points, for example "Use of
  available revolving credit" or "Recent credit applications".
- **A low-risk application declined only because the offered rate is too low** is told exactly that:
  *"Offered rate 6.00% is below the 8.82% needed to cover lending costs"*. It is not given a misleading
  list of weaknesses.
- **An application too risky at any rate** up to LendingClub's maximum is told that too.

**Monitoring:** `GET /monitoring` computes PSI for the score and each input, over the most recent
applications against the development sample. Below 0.1 is stable, 0.1–0.25 means investigate, and above
0.25 means shifted. `GET /model` describes the model.

**Deploy to Google Cloud Run** (London region):

```bash
PROJECT_ID=your-project ./deploy/cloud-run/deploy.sh
```

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py                    # 7 files, ~32 MB -> data/loans_raw.parquet
dbt build --project-dir dbt --profiles-dir dbt     # models + data tests (incl. leakage test)
python run_pipeline.py                             # all results, charts, artefacts/model.json (~15 s)
pytest -q
```

On a Mac, LightGBM needs `brew install libomp`.

## Repository

| Path | What it is |
| --- | --- |
| `dbt/` | Staging, features, modelling sample, vintages; tests for leakage, time order, plausible bad rates |
| `src/creditscore/binning.py` | Monotonic WoE binning with missing-value bins, information value |
| `src/creditscore/scorecard.py` | Feature selection, logistic regression, points scaling, reason codes, JSON export |
| `src/creditscore/challenger.py` | LightGBM, grade-only and grade + score models |
| `src/creditscore/reject_inference.py` | The simulated-policy experiment and four methods |
| `src/creditscore/strategy.py` | Expected-return rule, profit by cost, decline curves, swap sets |
| `src/creditscore/groups.py` | Outcomes and calibration by customer group |
| `src/creditscore/decision.py`, `api/` | Decision engine and FastAPI service |
| `run_pipeline.py` | Runs everything; writes `outputs/`, `figures/`, `artefacts/model.json` |
| `docs/model_card.md` | Intended use, data, performance, policy, customer outcomes, monitoring, weaknesses |
| `tests/` | 25 tests: binning, scaling, metrics, reject inference, strategy, API, and the claims above on real data |
| `Dockerfile`, `deploy/cloud-run/` | Container and Cloud Run deployment |

## Limitations

- **US peer-to-peer loans from 2009–2013.** The methods transfer; the numbers do not.
- **Approved loans only.** Every result describes LendingClub's approved population, not all applicants.
- **No bureau score in the data.** The scorecard's absolute power is limited by that, not by the method.
- **Lending cost is an assumption.** The deployed policy uses 10% to show the mechanics; the right figure
  is the lender's own.
- **Returns use what each loan repaid over its life,** with no discounting for timing.
