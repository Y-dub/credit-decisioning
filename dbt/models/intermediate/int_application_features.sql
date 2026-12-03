-- Model inputs: only what is known when the application is made.
-- Excluded on purpose (tests/no_leakage_in_features.sql enforces this):
--   payments, recoveries, loan status         known only after the loan has run
--   LendingClub grade, sub-grade, rate, instalment   outputs of LendingClub's own model
--   addr_state                                excluded by policy: a location proxy (see the model card)

select
    loan_id,
    loan_amount,
    annual_income,
    loan_amount / nullif(annual_income, 0)                         as loan_to_income,
    case
        when emp_length = '< 1 year' then 0
        when emp_length = '10+ years' then 10
        else try_cast(regexp_extract(emp_length, '^(\d+)', 1) as integer)
    end                                                            as emp_length_years,  -- null = not given
    home_ownership,
    verification_status,
    purpose,
    dti,
    delinq_2yrs,
    inq_last_6mths,
    datediff('month', earliest_cr_line, issue_date)                as credit_history_months,
    mths_since_last_delinq,                                         -- null = no delinquency on file
    open_acc,
    pub_rec,
    pub_rec_bankruptcies,
    revol_bal,
    revol_util,
    total_acc
from {{ ref('stg_loans') }}
