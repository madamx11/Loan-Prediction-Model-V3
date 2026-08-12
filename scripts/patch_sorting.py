import json

path = 'Loan_Approval_Prediction_System(3.1).ipynb'
with open(path, 'r') as f:
    nb = json.load(f)

modified = False
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        src_str = "".join(cell['source'])
        
        old_sort = "results_df = pd.DataFrame(results).sort_values('F1 Score', ascending=False).reset_index(drop=True)"
        new_sort = "results_df = pd.DataFrame(results).sort_values(['ROC AUC', 'Precision'], ascending=[False, False]).reset_index(drop=True)"
        
        if old_sort in src_str:
            src_str = src_str.replace(old_sort, new_sort)
            lines = src_str.splitlines(True)
            cell['source'] = lines
            
            # Clear outputs so it re-runs cleanly
            cell['outputs'] = []
            cell['execution_count'] = None
            modified = True

if modified:
    with open(path, 'w') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print("Patched notebook sorting!")
else:
    print("No changes made.")
