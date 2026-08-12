with open('build_notebook.py', 'r') as f:
    text = f.read()

old_md = """    ## Phase 19 — Comprehensive Model Comparison & Ranking

    > [!NOTE]
    > All metrics in this table are computed on the **validation set (20%)** and were used for model *selection* only.
    > The final honest performance is reported in Phase 16 (held-out test set)."""

new_md = """    ## Phase 19 — Comprehensive Model Comparison & Ranking

    This table compares all baseline models against the **Final Tuned Model**.
    - Baseline metrics were computed on the **validation set**.
    - Tuned model metrics were computed on the **held-out test set**."""

text = text.replace(old_md, new_md)

old_code = """    # ── Baseline Model Comparison & Ranking ─────────────────────────────────
    ranking = results_df.copy()
    ranking['CV Mean F1'] = ranking['Model'].map(
        dict(zip(cv_df['Model'], cv_df['Mean F1']))
    )
    ranking = ranking.sort_values('F1 Score', ascending=False).reset_index(drop=True)"""

new_code = """    # ── Final Model Comparison & Ranking ────────────────────────────────────
    ranking = results_df.copy()
    ranking['CV Mean F1'] = ranking['Model'].map(
        dict(zip(cv_df['Model'], cv_df['Mean F1']))
    )
    
    # Append the Tuned Model from Phase 16
    tuned_row = pd.DataFrame([{
        'Model': f'Tuned {best_model_name}',
        'Preprocessor': 'Tuned',
        'Accuracy': final_metrics['Accuracy'],
        'Precision': final_metrics['Precision'],
        'Recall': final_metrics['Recall'],
        'F1 Score': final_metrics['F1 Score'],
        'ROC AUC': final_metrics['ROC AUC'],
        'Balanced Accuracy': final_metrics['Balanced Accuracy'],
        'CV Mean F1': search.best_score_ if 'search' in locals() else np.nan
    }])
    ranking = pd.concat([ranking, tuned_row], ignore_index=True)

    ranking = ranking.sort_values('F1 Score', ascending=False).reset_index(drop=True)"""

text = text.replace(old_code, new_code)

# Make sure plotting highlights the tuned model instead of baseline best
old_plot = """        colors = ['gold' if m == best_model_name else 'steelblue' for m in sorted_df['Model']]"""
new_plot = """        colors = ['gold' if 'Tuned' in str(m) else 'steelblue' for m in sorted_df['Model']]"""
text = text.replace(old_plot, new_plot)

with open('build_notebook.py', 'w') as f:
    f.write(text)

print("Patch applied.")
