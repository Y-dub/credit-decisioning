-- A guard on the outcome definition: each sample's bad rate should be in a plausible range.
select sample, avg(is_bad) as bad_rate
from {{ ref('fct_model_sample') }}
where sample <> 'excluded'
group by 1
having avg(is_bad) not between 0.05 and 0.25
