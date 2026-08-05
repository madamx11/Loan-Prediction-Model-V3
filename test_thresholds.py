import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score

# Load the saved model and metadata
model = joblib.load('model_export/loan_approval_pipeline.joblib')
import json
with open('model_export/model_metadata.json', 'r') as f:
    meta = json.load(f)

# Load data
df = pd.read_csv(meta['dataset'])

# Re-apply Phase 7 data fixes
df['HIDDEN_DEBT_AMOUNT'] = np.maximum(0, df['EXISTING_CREDIT_EXPOSURE'] - df['TOTAL_LIABILITIES'])
df['TOTAL_LIABILITIES'] = np.maximum(df['TOTAL_LIABILITIES'], df['EXISTING_CREDIT_EXPOSURE'])
df['DEBT_TO_INCOME_RATIO'] = df['TOTAL_LIABILITIES'] / (df['MONTHLY_INCOME'] + 1e-6)

# Encoding and drops
target_map = meta['target_encoding']
df['LOAN_STATUS'] = df['LOAN_STATUS'].map(target_map)
df = df.drop(columns=['APPLICANT_ID', 'BUSINESS_SCORE', 'APPLICANT_RISK_TIER'], errors='ignore')

X = df.drop(columns=['LOAN_STATUS'])
y = df['LOAN_STATUS']

# The pipeline might expect certain columns. Let's see if we need feature engineering or if pipeline handles it.
# Wait, looking at the notebook, feature engineering happens BEFORE the pipeline!
# Let's apply feature engineering just like the notebook did.
eps = 1e-6
X['LOAN_TO_INCOME'] = X['REQUESTED_LOAN_AMOUNT'] / (X['MONTHLY_INCOME'] + eps)
X['NET_DISPOSABLE_INCOME'] = X['MONTHLY_INCOME'] - X['TOTAL_LIABILITIES']
X['SAVINGS_RATE'] = X['AVERAGE_MONTHLY_SAVINGS'] / (X['MONTHLY_INCOME'] + eps)
X['PAYMENT_RELIABILITY'] = (X['CREDIT_CARD_PAYMENT_HISTORY'] + X['UTILITY_PAYMENT_HISTORY']) / 2.0
X['CREDIT_STRESS_INDEX'] = X['DEBT_TO_INCOME_RATIO'] * X['CREDIT_UTILISATION_RATIO']
X['CIBIL_DTI_SCORE'] = X['CIBIL_SCORE'] * (1.0 - X['DEBT_TO_INCOME_RATIO'])
X['CIBIL_STABILITY'] = X['CIBIL_SCORE'] * X['INCOME_STABILITY_SCORE'] / 100.0
X['DEFAULT_STRESS'] = X['PREVIOUS_LOAN_DEFAULT'] * X['CREDIT_UTILISATION_RATIO']
X['LOAN_BURDEN'] = X['REQUESTED_LOAN_AMOUNT'] / (X['AVERAGE_MONTHLY_SAVINGS'] + eps)
X['INCOME_LEVERAGE'] = X['TOTAL_LIABILITIES'] / (X['MONTHLY_INCOME'] + eps)
X['DISPOSABLE_TO_LOAN'] = X['NET_DISPOSABLE_INCOME'] / (X['REQUESTED_LOAN_AMOUNT'] / 12.0 + eps)
X['RELIABILITY_CIBIL'] = X['PAYMENT_RELIABILITY'] * X['CIBIL_SCORE']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=meta['random_state'], stratify=y)

# Get probability predictions on test set
probs = model.predict_proba(X_test)[:, 1]

print("Threshold | Accuracy | Precision | Recall (Approvals Caught)")
print("-" * 65)
for t in [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]:
    preds = (probs >= t).astype(int)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    print(f"{t:<9.2f} | {acc*100:<8.1f}% | {prec*100:<9.1f}% | {rec*100:<9.1f}%")
