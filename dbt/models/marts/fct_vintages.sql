-- Bad rate and realised return by issue quarter and LendingClub grade.

select
    date_trunc('quarter', issue_date)          as issue_quarter,
    lc_grade,
    count(*)                                   as loans,
    round(avg(is_bad), 4)                      as bad_rate,
    round(sum(net_return) / sum(funded_amount), 4) as net_return_rate
from {{ ref('stg_loans') }}
group by all
order by 1, 2
