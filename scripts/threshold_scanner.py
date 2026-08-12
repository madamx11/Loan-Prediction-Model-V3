import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score
import json

# Try to load the model
try:
    model = joblib.load('model_export/loan_approval_pipeline.joblib')
    with open('model_export/model_metadata.json', 'r') as f:
        meta = json.load(f)
except Exception as e:
    print(f"Could not load model: {e}")
    exit(1)

# Load data
df = pd.read_csv(meta['dataset'])

# Data cleaning
df['HIDDEN_DEBT_AMOUNT'] = np.maximum(0, df['EXISTING_CREDIT_EXPOSURE'] - df['TOTAL_LIABILITIES'])
df['TOTAL_LIABILITIES'] = np.maximum(df['TOTAL_LIABILITIES'], df['EXISTING_CREDIT_EXPOSURE'])
df['DEBT_TO_INCOME_RATIO'] = df['TOTAL_LIABILITIES'] / (df['MONTHLY_INCOME'] + 1e-6)

# Encode target
df['LOAN_STATUS'] = df['LOAN_STATUS'].map(meta['target_encoding'])
df = df.drop(columns=['APPLICANT_ID', 'BUSINESS_SCORE', 'APPLICANT_RISK_TIER'], errors='ignore')

X = df.drop(columns=['LOAN_STATUS'])
y = df['LOAN_STATUS']

# Engineer Features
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

# Ensure column order matches
X = X[meta['feature_columns']]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=meta['random_state'], stratify=y)

probs = model.predict_proba(X_test)[:, 1]

print("Threshold | Precision | Recall | Accuracy | Default Rate (100 - Prec)")
print("-" * 75)

for t in np.arange(0.50, 0.96, 0.05):
    preds = (probs >= t).astype(int)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    def_rate = 100.0 - (prec * 100)
    
    marker = "⭐ RECOMMENDED" if prec >= 0.90 and prec < 0.95 else ""
    marker = "🏆 >95% PRECISION" if prec >= 0.95 else marker
    
    print(f"{t:.2f}      | {prec*100:04.1f}%     | {rec*100:04.1f}%  | {acc*100:04.1f}%   | {def_rate:04.1f}%       {marker}")

