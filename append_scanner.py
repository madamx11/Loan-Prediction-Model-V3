import json

path = 'Loan_Approval_Prediction_System(3.1).ipynb'
with open(path, 'r') as f:
    nb = json.load(f)

# The code to append
code_src = """# ── OPTIONAL: Threshold Scanner for 90%+ Precision ────────────────────────
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score

print("Threshold | Precision | Recall | Accuracy | Default Rate (100 - Prec)")
print("-" * 75)

for t in np.arange(0.50, 0.96, 0.05):
    preds = (y_proba_final >= t).astype(int)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    def_rate = 100.0 - (prec * 100)
    
    marker = "⭐ RECOMMENDED" if prec >= 0.90 and prec < 0.95 else ""
    marker = "🏆 >95% PRECISION" if prec >= 0.95 else marker
    
    print(f"{t:.2f}      | {prec*100:04.1f}%     | {rec*100:04.1f}%  | {acc*100:04.1f}%   | {def_rate:04.1f}%       {marker}")
"""

# Check if it already exists
exists = any("Threshold Scanner" in "".join(c['source']) for c in nb['cells'])

if not exists:
    new_cell = {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [line + '\n' for line in code_src.split('\n')]
    }
    
    # insert before the final sample prediction or at the end
    nb['cells'].append(new_cell)
    
    with open(path, 'w') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print("Scanner appended!")
else:
    print("Scanner already exists.")
