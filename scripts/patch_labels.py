import json

path = 'Loan_Approval_Prediction_System(3.1).ipynb'
try:
    with open(path, 'r') as f:
        nb = json.load(f)

    modified = False
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            src_str = "".join(cell['source'])
            
            old1 = "# ── Final comparison table"
            new1 = "# ── Baseline Model Comparison & Ranking"
            
            old2 = "FINAL MODEL PERFORMANCE —"
            new2 = "Final Tuned"
            
            # For exact replacement based on current format
            old2_exact = "print(f\"  FINAL MODEL PERFORMANCE — {best_model_name} (Tuned)\")"
            new2_exact = "print(f\"  Final Tuned {best_model_name} Metrics\")"
            
            if old1 in src_str or old2_exact in src_str:
                src_str = src_str.replace(old1, new1)
                src_str = src_str.replace(old2_exact, new2_exact)
                lines = src_str.splitlines(True)
                cell['source'] = lines
                
                # Clear outputs to force re-run
                cell['outputs'] = []
                cell['execution_count'] = None
                modified = True

    if modified:
        with open(path, 'w') as f:
            json.dump(nb, f, indent=1, ensure_ascii=False)
        print("Patched Loan_Approval_Prediction_System(3.1).ipynb!")
    else:
        print("No changes needed in (3.1).")
except FileNotFoundError:
    print("Notebook (3.1) not found.")

