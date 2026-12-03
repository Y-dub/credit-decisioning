-- 36-month LendingClub loans issued 2007-2013, one row per loan, with the final outcome.
-- Every 36-month loan in this extract has finished (fully paid or charged off), so the outcome is known.
-- Loans flagged "Does not meet the credit policy" were made under an older policy and are excluded.

select
    loan_id,
    issue_d                                              as issue_date,
    date_trunc('month', issue_d)                         as issue_month,
    loan_status,
    case when loan_status = 'Charged Off' then 1 else 0 end as is_bad,
    funded_amnt                                          as funded_amount,
    total_pymnt                                          as total_received,
    total_pymnt - funded_amnt                            as net_return,       -- £ over the life of the loan
    (total_pymnt - funded_amnt) / funded_amnt            as net_return_rate,
    -- LendingClub's own risk assessment and price: the incumbent ("champion"), never a model input
    grade                                                as lc_grade,
    sub_grade                                            as lc_sub_grade,
    int_rate                                             as lc_interest_rate,
    -- application data
    loan_amnt                                            as loan_amount,
    emp_length,
    home_ownership,
    annual_inc                                           as annual_income,
    verification_status,
    purpose,
    addr_state,
    dti,
    delinq_2yrs,
    earliest_cr_line,
    inq_last_6mths,
    mths_since_last_delinq,
    open_acc,
    pub_rec,
    revol_bal,
    revol_util,
    total_acc,
    pub_rec_bankruptcies
from read_parquet('{{ var("raw_path") }}')
where trim(term) = '36'
  and loan_status in ('Fully Paid', 'Charged Off')
