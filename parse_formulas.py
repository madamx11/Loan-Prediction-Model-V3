import re

features = """
1. APPLICANT_ID: Unique applicant ID
2. AGE: Applicant age
3. APPLICANT_ARCHETYPE: Salaried Professional, Self-Employed, Gig Worker, Farmer, Retired, etc.
4. EMPLOYMENT_TYPE: Private Salaried, Government, Self-Employed, Gig / Contractual, etc.
5. YEARS_AT_CURRENT_JOB: Job tenure in years
6. CITY_TIER: 1=Metro, 2=Urban, 3=Rural
7. MONTHLY_INCOME: Current month income
8. AVG_MONTHLY_INCOME: Average monthly income over time
9. INCOME_STABILITY_SCORE: Income stability (0–100)
10. FIXED_MONTHLY_COMMITMENTS: Regular financial obligations
11. AVERAGE_VARIABLE_MONTHLY_EXPENSES: Non-fixed spending
12. PREVIOUS_LOAN_DEFAULT: 1 = has defaulted, 0 = no default
13. EXISTING_CREDIT_EXPOSURE: Total outstanding credit
14. PAST_30_DAYS_ACTIVE_LOANS: Count of active loans
15. TOTAL_LIABILITIES: Aggregate financial obligations
16. SAVINGS_CONSISTENCY: Savings regularity (0–1)
17. AVERAGE_MONTHLY_SAVINGS: Average savings
18. DEBT_TO_INCOME_RATIO: Key underwriting metric
19. CREDIT_UTILISATION_RATIO: Credit utilisation (0–1)
20. CREDIT_CARD_PAYMENT_HISTORY: Payment reliability (0–100)
21. UTILITY_PAYMENT_HISTORY: Bill payment reliability (0–100)
22. BANKING_RELATIONSHIP_DURATION: Years as bank customer
23. INCOME_TAX_FILING_BEHAVIOUR: Regular Filer / Irregular Filer / Non-Filer
24. SALARY_ACCOUNT_INDICATOR: 1 = salary deposited here
25. DIGITAL_BANKING_ACTIVITY: Digital engagement (0–100)
26. CIBIL_SCORE: Indian credit bureau score (300–900)
27. LOAN_PURPOSE: Reason for loan
28. REQUESTED_LOAN_AMOUNT: Amount requested
29. BUSINESS_SCORE: Internal generator score (Leakage)
30. LOAN_STATUS: Target (APPROVED / REJECTED)
31. APPLICANT_RISK_TIER: Derived Risk Tier
""".strip().split('\n')

with open('build_notebook.py') as f:
    text = f.read()

rules = []
for line in text.split('\n'):
    if 'record_validation' in line:
        rules.append(line)

print("Parsed rules successfully.")
