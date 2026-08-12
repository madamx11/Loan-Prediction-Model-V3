import json

path = 'Loan_Approval_Prediction_System(3.1).ipynb'
try:
    with open(path, 'r') as f:
        nb = json.load(f)

    # 1. Inject os.makedirs into the imports cell
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            src = "".join(cell['source'])
            if 'import os' in src and 'os.makedirs' not in src:
                src = src.replace('import os', "import os\\nos.makedirs('plots', exist_ok=True)")
                cell['source'] = src.splitlines(True)
                break

    # 2. Update all plt.savefig calls
    modified = False
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            lines = cell.get('source', [])
            for i, line in enumerate(lines):
                if "plt.savefig(" in line and "plots/" not in line:
                    lines[i] = line.replace("plt.savefig('fig_", "plt.savefig('plots/fig_")
                    lines[i] = lines[i].replace("plt.savefig(f'fig_", "plt.savefig(f'plots/fig_")
                    modified = True
            cell['source'] = lines

    if modified:
        with open(path, 'w') as f:
            json.dump(nb, f, indent=1, ensure_ascii=False)
        print("Patched Loan_Approval_Prediction_System(3.1).ipynb!")
    else:
        print("No changes needed in (3.1).")
except Exception as e:
    print(f"Error: {e}")

