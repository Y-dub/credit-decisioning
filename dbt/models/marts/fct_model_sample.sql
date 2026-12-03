-- One row per loan: features, outcome, economics and the time-based sample it belongs to.
--   development  Jan 2009 - Jun 2012   fit binning and models
--   validation   Jul 2012 - Dec 2012   choose settings
--   test         2013                  out-of-time results reported in the README

select
    s.loan_id,
    s.issue_date,
    s.issue_month,
    case
        when s.issue_date >= '{{ var("test_start") }}'        then 'test'
        when s.issue_date >= '{{ var("validation_start") }}'  then 'validation'
        when s.issue_date >= '{{ var("development_start") }}' then 'development'
        else 'excluded'
    end as sample,
    f.* exclude (loan_id),
    s.is_bad,
    s.funded_amount,
    s.net_return,
    s.net_return_rate,
    s.lc_grade,
    s.lc_sub_grade,
    s.lc_interest_rate,
    s.addr_state
from {{ ref('stg_loans') }} s
join {{ ref('int_application_features') }} f using (loan_id)
