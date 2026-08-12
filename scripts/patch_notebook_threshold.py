import json
import re

path = 'Loan_Approval_Prediction_System(3.1).ipynb'
with open(path, 'r') as f:
    nb = json.load(f)

modified = False
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        src_str = "".join(cell['source'])
        orig_str = src_str
        
        # 1. Training Evaluation
        src_str = re.sub(
            r"t_start = time\.time\(\)\n\s+y_pred = pipe\.predict\(X_test\)\n\s+pred_time = time\.time\(\) - t_start\n\n\s+y_proba = pipe\.predict_proba\(X_test\)\[:, 1\] if hasattr\(model, 'predict_proba'\) else None",
            r"t_start = time.time()\n    y_proba = pipe.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None\n    if y_proba is not None:\n        y_pred = (y_proba >= 0.70).astype(int)\n    else:\n        y_pred = pipe.predict(X_test)\n    pred_time = time.time() - t_start",
            src_str
        )
        
        # 2. Plotting Evaluation
        src_str = re.sub(
            r"y_pred = pipeline\.predict\(X_test\)\n\s+y_proba = pipeline\.predict_proba\(X_test\)\[:, 1\] if hasattr\(pipeline\.named_steps\['classifier'\], 'predict_proba'\) else None",
            r"y_proba = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline.named_steps['classifier'], 'predict_proba') else None\n    if y_proba is not None:\n        y_pred = (y_proba >= 0.70).astype(int)\n    else:\n        y_pred = pipeline.predict(X_test)",
            src_str
        )
        
        # 3. Final Model Evaluation
        src_str = re.sub(
            r"y_pred_final = tuned_pipeline\.predict\(X_test\)\n\s*y_proba_final = tuned_pipeline\.predict_proba\(X_test\)\[:, 1\]",
            r"y_proba_final = tuned_pipeline.predict_proba(X_test)[:, 1]\n# Apply 0.70 Threshold for Precision\ny_pred_final = (y_proba_final >= 0.70).astype(int)",
            src_str
        )
        
        # 4. Sample inference
        src_str = re.sub(
            r"prediction = loaded_pipeline\.predict\(sample\)\[0\]\n\s*probability = loaded_pipeline\.predict_proba\(sample\)\[0\]",
            r"probability = loaded_pipeline.predict_proba(sample)[0]\n# Apply 0.70 Threshold for Precision\nprediction = 1 if probability[1] >= 0.70 else 0",
            src_str
        )

        if src_str != orig_str:
            lines = src_str.splitlines(True)
            cell['source'] = lines
            cell['outputs'] = []
            cell['execution_count'] = None
            modified = True

if modified:
    with open(path, 'w') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print("Patched Loan_Approval_Prediction_System(3.1).ipynb!")
else:
    print("No changes applied.")
