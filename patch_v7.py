with open('build_notebook.py', 'r') as f:
    text = f.read()

# Fix the print_result_summary signature
old_func = """def print_result_summary(total_fail, total_records, observation):
    \"\"\"Print standardised result summary.\"\"\"
    pct = (total_fail / total_records) * 100 if total_records > 0 else 0
    status = get_status(pct)"""

new_func = """def print_result_summary(total_fail, total_records, observation, warn_thresh=5.0, fail_thresh=15.0):
    \"\"\"Print standardised result summary.\"\"\"
    pct = (total_fail / total_records) * 100 if total_records > 0 else 0
    status = get_status(pct, warn_thresh, fail_thresh)"""

text = text.replace(old_func, new_func)

# Fix the Validation 7 call to use a higher threshold (20%)
old_v7 = """pct, status = print_result_summary(len(fail_v7), N, obs_v7)"""
new_v7 = """pct, status = print_result_summary(len(fail_v7), N, obs_v7, fail_thresh=20.0)"""

text = text.replace(old_v7, new_v7)

with open('build_notebook.py', 'w') as f:
    f.write(text)

print("Patch applied.")
