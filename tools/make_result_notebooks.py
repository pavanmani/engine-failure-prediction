"""Builds notebooks/02_model_results.ipynb and 03_rl_results.ipynb.

They only DISPLAY saved results (tables from reports/, figures from
reports/figures/), so they run in seconds and never retrain anything.
"""
import nbformat as nbf


def build(path, title, intro, cells):
    nb = nbf.v4.new_notebook()
    nb.cells.append(nbf.v4.new_markdown_cell(f"# {title}\n{intro}"))
    nb.cells.append(nbf.v4.new_code_cell(
        "import sys, json; sys.path.insert(0, '..')\n"
        "import pandas as pd\nfrom IPython.display import Image, Markdown, display\nimport config\n"
        "fig = lambda name: display(Image(filename=str(config.FIGURES_DIR / name)))"))
    for kind, text in cells:
        nb.cells.append(nbf.v4.new_markdown_cell(text) if kind == "md" else nbf.v4.new_code_cell(text))
    nbf.write(nb, path)


build("notebooks/02_model_results.ipynb", "02 - RUL prediction results",
      "LSTM vs GRU vs CNN-LSTM on C-MAPSS FD001 (mean +/- std over 3 seeds). Test RMSE is against RUL capped at 125.", [
    ("md", "## Final table"),
    ("code", "display(Markdown((config.REPORTS_DIR / 'results_table.md').read_text(encoding='utf-8')))"),
    ("md", "## Tuning grid (seed 42, chosen on validation RMSE)"),
    ("code", "for m in ['lstm', 'gru', 'cnn_lstm']:\n"
             "    display(pd.read_csv(config.REPORTS_DIR / f'tuning_{m}.csv').sort_values('val_rmse'))"),
    ("md", "## Same models against UNCAPPED true RUL (for comparison with papers)"),
    ("code", "s = json.loads((config.REPORTS_DIR / 'results_summary.json').read_text())\n"
             "pd.DataFrame({m: {'test_rmse_uncapped': round(v['test_rmse_uncapped']['mean'], 2), 'params': int(v['params']['mean'])} for m, v in s.items()})"),
    ("md", "## Figures"),
    ("code", "for f in ['model_comparison.png', 'training_curves.png', 'pred_vs_true_cnn_lstm.png', 'error_hist_cnn_lstm.png', 'rul_trajectories.png']: fig(f)"),
    ("md", "## Architectures (layer output shapes and parameters)"),
    ("code", "for m in ['lstm', 'gru', 'cnn_lstm']:\n"
             "    print((config.REPORTS_DIR / f'summary_{m}.txt').read_text(encoding='utf-8'), '\\n')"),
])

build("notebooks/03_rl_results.ipynb", "03 - RL maintenance scheduler results",
      "Policies trained/tuned on engines 1-80, evaluated on unseen engines 81-100 using out-of-fold CNN-LSTM predictions.", [
    ("md", "## Policy tables per cost ratio"),
    ("code", "display(Markdown((config.REPORTS_DIR / 'rl_results.md').read_text(encoding='utf-8')))"),
    ("md", "## Figures"),
    ("code", "for f in ['rl_policy_comparison.png', 'rl_cost_sweep.png', 'rl_dqn_learning_curve.png']: fig(f)"),
    ("md", "## 5-fold engine cross-validation (ratio 10, every engine evaluated once, unseen)\n"
           "One engine is 5 % of the 81-100 split, so the comparison is repeated over all 100 engines."),
    ("code", "display(Markdown((config.REPORTS_DIR / 'rl_cv_results.md').read_text(encoding='utf-8')))\n"
             "fig('rl_cv_comparison.png')"),
    ("md", "## Sensitivity to prediction noise (stub predictor with time-correlated noise)"),
    ("code", "display(Markdown((config.REPORTS_DIR / 'rl_noise.md').read_text(encoding='utf-8')))\n"
             "fig('rl_noise_sensitivity.png')"),
])
