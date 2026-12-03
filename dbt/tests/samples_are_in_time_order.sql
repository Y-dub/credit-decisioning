-- Development < validation < test, with no overlap.
with r as (
    select sample, min(issue_date) as first_issue, max(issue_date) as last_issue
    from {{ ref('fct_model_sample') }} group by 1
)
select * from r d, r v, r t
where d.sample = 'development' and v.sample = 'validation' and t.sample = 'test'
  and not (d.last_issue < v.first_issue and v.last_issue < t.first_issue)
