# Model card: application credit scorecard and decision policy

## What it is

An application scorecard for unsecured 36-month personal loans. It gives a points score built from ten
pieces of application data, and a probability of default (PD) that combines the score with the
lender's grade. A decision rule then approves, refers or declines by comparing the expected return at
the offered interest rate with the cost of lending.

## Intended use

- **For:** demonstrating how such a model is developed, validated, governed and served.
- **Not for:** real lending decisions. It was built on US peer-to-peer loans from 2009–2013, and it has
  not been validated for any current population or product.

## Data

- **Source:** LendingClub loans issued 2007–2013, every loan with its final outcome (all 36-month loans
  in the extract have finished).
- **Bad:** the loan was charged off.
- **Excluded:** 60-month loans (not all finished), loans flagged "does not meet the credit policy", and
  2007–08 loans (small volumes, a different policy).

| Sample | Issued | Loans | Bad rate |
| --- | --- | --- | --- |
| Development | Jan 2009 – Jun 2012 | 42,250 | 11.8% |
| Validation | Jul – Dec 2012 | 28,503 | 13.5% |
| Out-of-time test | 2013 | 100,422 | 12.3% |

**Known limitation of the data:** it only contains loans LendingClub approved. Results describe
LendingClub's approved population, not every applicant.

## Inputs

There are 10 scorecard features, kept from 18 candidates. A feature is kept if its information value is
at least 0.01; of any pair correlated above 0.6, the higher-information one is kept. The threshold was
chosen on the validation sample.

The features are:
- use of revolving credit
- annual income
- loan-to-income
- credit applications in the last 6 months
- loan purpose
- debt-to-income
- home ownership
- length of credit history
- total accounts
- length of employment

**Deliberately excluded:**
- **Anything known only after the loan is made** (payments, recoveries, status). A dbt test fails if
  such a column reaches the feature table.
- **LendingClub's grade, sub-grade, interest rate and instalment as score inputs.** They are outputs of
  LendingClub's own model. The grade is used separately as the champion, and combined with the score in
  the challenger PD.
- **State of residence.** Location can stand in for protected characteristics. Leaving it out cost
  0.0005 Gini on the test year.

## Performance (2013, out of time)

| Model | Gini | KS |
| --- | --- | --- |
| Scorecard alone | 0.252 | 0.182 |
| LightGBM, same features | 0.265 | 0.189 |
| LendingClub sub-grade (champion) | 0.298 | 0.219 |
| **Sub-grade + scorecard (challenger, deployed PD)** | **0.306** | **0.222** |

- **Calibration:** the challenger predicted a 12.7% bad rate for 2013, against 12.3% actual. By PD decile
  it is within 1.4 points everywhere.
- **Stability:** score PSI from development to test is 0.02.

## Decision policy

- **Approve** when expected return per £ lent > cost + 1 point; **decline** when < cost − 1 point;
  **refer** in between.
- **Expected return** = (1 − PD) × return if repaid at the offered rate + PD × average return if charged
  off. Both returns are estimated on the development loans.
- **The deployed cost (10% of the amount lent, over the loan) is an assumption**, not a measured cost.
  The README shows results from 0% to 12%.

## Customer outcomes

- **Explanations:**
  - Every decline returns its main reasons, which are the features where the applicant lost the most
    points.
  - Low-risk applicants declined because the offered rate is below cost are told that instead, with the
    minimum rate that would be approved.
  - Applicants too risky to approve at any rate up to LendingClub's maximum are told that.
- **Accuracy by group on the 2013 test**, as the ratio of predicted to actual bad rate:
  - income band: 0.96–1.16
  - home ownership: 0.96–1.11
  - employment length: 1.00–1.05
  - region: 0.97–1.07

  The model slightly over-predicts risk for higher earners and mortgage holders. That makes it slightly
  stricter with them than their outcomes justify.
- **No protected characteristics are in the data**, so a fairness test in the Equality Act sense is not
  possible. Before any real use, a lender would need to test outcomes by protected characteristic, for
  example with proxy methods or a consented survey.

## Monitoring

`GET /monitoring` compares the score distribution and each input's bin distribution for the most recent
applications (default 5,000) with the development sample, using PSI:
- below 0.1: stable
- 0.1–0.25: investigate
- above 0.25: shifted, so review the model

Outcome monitoring (actual against predicted bad rate by vintage) needs repayment data, which the API
does not have. It would run as a batch job.

## Known weaknesses

- **No credit-bureau score in the data.** This is the main reason the scorecard alone trails
  LendingClub's grade.
- **Reject inference cannot fix the level of risk for applicants an earlier policy declined on
  information the model lacks.** In the simulation, every method under-predicted that region, and the
  methods that moved the level did so through an assumed factor. A random test group of approvals is the
  reliable fix.
- **Near break-even (6–9% cost), the decision rule loses money against approving everyone.**
  Expected-return estimates are not precise enough to choose between marginal loans.
