import joblib
import pandas as pd
import json

# 1. Load the pre-trained model and metadata (This takes < 1 second)
print("Loading model from disk...")
model = joblib.load("model_export/loan_approval_pipeline.joblib")

with open("model_export/model_metadata.json", "r") as f:
    meta = json.load(f)

# 2. Define a new applicant's data
# In the real world, this data would come from a web form or mobile app
new_applicant = pd.DataFrame([{
    "AGE": 34,
    "APPLICANT_ARCHETYPE": "Urban Professional",
    "EMPLOYMENT_TYPE": "Salaried",
    "YEARS_AT_CURRENT_JOB": 5,
    "CITY_TIER": "Tier 1",
    "MONTHLY_INCOME": 85000,
    "AVG_MONTHLY_INCOME": 82000,
    "INCOME_STABILITY_SCORE": 85,
    "FIXED_MONTHLY_COMMITMENTS": 12000,
    "AVERAGE_VARIABLE_MONTHLY_EXPENSES": 25000,
    "PREVIOUS_LOAN_DEFAULT": 0,
    "EXISTING_CREDIT_EXPOSURE": 150000,
    "PAST_30_DAYS_ACTIVE_LOANS": 1,
    "TOTAL_LIABILITIES": 150000,
    "SAVINGS_CONSISTENCY": 80,
    "AVERAGE_MONTHLY_SAVINGS": 30000,
    "DEBT_TO_INCOME_RATIO": 1.76,
    "CREDIT_UTILISATION_RATIO": 35.5,
    "CREDIT_CARD_PAYMENT_HISTORY": 95,
    "UTILITY_PAYMENT_HISTORY": 100,
    "BANKING_RELATIONSHIP_DURATION": 60,
    "INCOME_TAX_FILING_BEHAVIOUR": "Filed On Time",
    "SALARY_ACCOUNT_INDICATOR": 1,
    "DIGITAL_BANKING_ACTIVITY": 88,
    "CIBIL_SCORE": 750,
    "LOAN_PURPOSE": "Home Renovation",
    "REQUESTED_LOAN_AMOUNT": 300000,
    "HIDDEN_DEBT_AMOUNT": 0,
    "LOAN_TO_INCOME": 3.52,
    "NET_DISPOSABLE_INCOME": -65000,
    "SAVINGS_RATE": 0.35,
    "PAYMENT_RELIABILITY": 97.5,
    "CREDIT_STRESS_INDEX": 62.48,
    "CIBIL_DTI_SCORE": -570,
    "CIBIL_STABILITY": 637.5,
    "DEFAULT_STRESS": 0,
    "LOAN_BURDEN": 10.0,
    "INCOME_LEVERAGE": 1.76,
    "DISPOSABLE_TO_LOAN": -2.6,
    "RELIABILITY_CIBIL": 73125.0
}])

# Ensure the columns match exactly what the model expects
new_applicant = new_applicant[meta['feature_columns']]

# 3. Make an instant prediction using the 0.70 Precision Threshold
probability = model.predict_proba(new_applicant)[0]
confidence = probability[1]

# Apply your NBFC business logic
if confidence >= 0.70:
    print(f"✅ APPROVED! (Confidence: {confidence*100:.1f}%)")
else:
    print(f"❌ REJECTED. (Confidence: {confidence*100:.1f}%) - Failed 70% threshold")
