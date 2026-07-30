# Dataset Specification — Payday Loan Approval Dataset v3

## Overview
- **File**: `payday_loan_approval_dataset_v3.csv`
- **Rows**: 6,000 applicants
- **Columns**: 31

## Column Reference

| # | Column | Type | Description |
|---|--------|------|-------------|
| 1 | APPLICANT_ID | Identifier | Unique applicant ID (drop before modelling) |
| 2 | AGE | Numeric | Applicant age |
| 3 | APPLICANT_ARCHETYPE | Categorical | Salaried Professional, Self-Employed, Gig Worker, Farmer, Retired, etc. |
| 4 | EMPLOYMENT_TYPE | Categorical | Private Salaried, Government, Self-Employed, Gig / Contractual, etc. |
| 5 | YEARS_AT_CURRENT_JOB | Numeric | Job tenure in years |
| 6 | CITY_TIER | Numeric | 1=Metro, 2=Urban, 3=Rural |
| 7 | MONTHLY_INCOME | Numeric | Current month income |
| 8 | AVG_MONTHLY_INCOME | Numeric | Average monthly income over time |
| 9 | INCOME_STABILITY_SCORE | Numeric | Income stability (0–100) |
| 10 | FIXED_MONTHLY_COMMITMENTS | Numeric | Regular financial obligations |
| 11 | AVERAGE_VARIABLE_MONTHLY_EXPENSES | Numeric | Non-fixed spending |
| 12 | PREVIOUS_LOAN_DEFAULT | Binary | 1 = has defaulted, 0 = no default |
| 13 | EXISTING_CREDIT_EXPOSURE | Numeric | Total outstanding credit |
| 14 | PAST_30_DAYS_ACTIVE_LOANS | Numeric | Count of active loans |
| 15 | TOTAL_LIABILITIES | Numeric | Aggregate financial obligations |
| 16 | SAVINGS_CONSISTENCY | Numeric | Savings regularity (0–1) |
| 17 | AVERAGE_MONTHLY_SAVINGS | Numeric | Average savings |
| 18 | DEBT_TO_INCOME_RATIO | Numeric | Key underwriting metric |
| 19 | CREDIT_UTILISATION_RATIO | Numeric | Credit utilisation (0–1) |
| 20 | CREDIT_CARD_PAYMENT_HISTORY | Numeric | Payment reliability (0–100) |
| 21 | UTILITY_PAYMENT_HISTORY | Numeric | Bill payment reliability (0–100) |
| 22 | BANKING_RELATIONSHIP_DURATION | Numeric | Years as bank customer |
| 23 | INCOME_TAX_FILING_BEHAVIOUR | Categorical | Regular Filer / Irregular Filer / Non-Filer |
| 24 | SALARY_ACCOUNT_INDICATOR | Binary | 1 = salary deposited here |
| 25 | DIGITAL_BANKING_ACTIVITY | Numeric | Digital engagement (0–100) |
| 26 | CIBIL_SCORE | Numeric | Indian credit bureau score (300–900) |
| 27 | LOAN_PURPOSE | Categorical | Reason for loan |
| 28 | REQUESTED_LOAN_AMOUNT | Numeric | Amount requested |
| 29 | BUSINESS_SCORE | Numeric | Internal generator score (LEAKAGE — drop) |
| 30 | LOAN_STATUS | Target | APPROVED / REJECTED |
| 31 | APPLICANT_RISK_TIER | Derived | Risk tier (LEAKAGE — drop) |

## Target Variable
- `LOAN_STATUS`: Binary — APPROVED or REJECTED

## Leakage Columns (MUST DROP)
- `BUSINESS_SCORE` — deterministic score used to generate the target
- `APPLICANT_RISK_TIER` — derived from BUSINESS_SCORE
