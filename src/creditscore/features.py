"""The model's inputs. Everything here is known at application time (dbt enforces the same list)."""

NUMERIC = [
    "loan_amount",
    "annual_income",
    "loan_to_income",
    "emp_length_years",
    "dti",
    "delinq_2yrs",
    "inq_last_6mths",
    "credit_history_months",
    "mths_since_last_delinq",
    "open_acc",
    "pub_rec",
    "pub_rec_bankruptcies",
    "revol_bal",
    "revol_util",
    "total_acc",
]
CATEGORICAL = ["home_ownership", "verification_status", "purpose"]
FEATURES = NUMERIC + CATEGORICAL

# Plain-English names for reason codes ("main reasons for this decision").
LABELS = {
    "loan_amount": "Loan amount",
    "annual_income": "Annual income",
    "loan_to_income": "Loan amount relative to income",
    "emp_length_years": "Length of employment",
    "dti": "Existing debt relative to income",
    "delinq_2yrs": "Missed payments in the last 2 years",
    "inq_last_6mths": "Recent credit applications",
    "credit_history_months": "Length of credit history",
    "mths_since_last_delinq": "Time since last missed payment",
    "open_acc": "Number of open credit accounts",
    "pub_rec": "Public records (e.g. judgments)",
    "pub_rec_bankruptcies": "Bankruptcies on file",
    "revol_bal": "Revolving credit balance",
    "revol_util": "Use of available revolving credit",
    "total_acc": "Total number of credit accounts",
    "home_ownership": "Home ownership",
    "verification_status": "Income verification",
    "purpose": "Purpose of the loan",
}
