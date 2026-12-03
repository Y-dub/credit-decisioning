-- The feature table must not contain anything known only after the loan, or LendingClub's own assessment.
select column_name
from information_schema.columns
where table_name = 'int_application_features'
  and (
       column_name ilike '%pymnt%' or column_name ilike '%recover%' or column_name ilike '%status%'
    or column_name ilike '%grade%' or column_name ilike '%int_rate%' or column_name ilike '%interest%'
    or column_name ilike '%installment%' or column_name ilike '%return%' or column_name ilike '%bad%'
    or column_name ilike '%prncp%' or column_name ilike '%state%' or column_name ilike '%last_credit_pull%'
  )
