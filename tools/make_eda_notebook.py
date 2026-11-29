"""Builds notebooks/01_eda.ipynb (run once; the notebook is then executed)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s))

md("# 01 - Exploratory data analysis: C-MAPSS FD001\n"
   "Goal: understand the data and justify the preprocessing choices in `src/data.py` "
   "(sensor selection, RUL cap, scaling). Figures are saved to `reports/figures/`.")
code("import sys; sys.path.insert(0, '..')\n"
     "import numpy as np, pandas as pd, matplotlib.pyplot as plt\n"
     "import config\nfrom src import data\n"
     "config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)\n"
     "train = data.add_rul(data.load_raw(config.TRAIN_FILE), cap=10**6)  # uncapped RUL for plots\n"
     "test = data.load_raw(config.TEST_FILE)\n"
     "print('train', train.shape, '| engines', train.unit.nunique())\n"
     "print('test ', test.shape, '| engines', test.unit.nunique())\n"
     "train.head()")
md("## 1. Engine lifetimes\nEngines fail after very different numbers of cycles, so the model must read "
   "the *sensor pattern*, not just count cycles.")
code("life = train.groupby('unit').cycle.max()\n"
     "print(life.describe())\n"
     "fig, ax = plt.subplots(figsize=(6,4))\nax.hist(life, bins=20, color='C0', edgecolor='white')\n"
     "ax.set_xlabel('Engine life (cycles until failure)'); ax.set_ylabel('Number of training engines')\n"
     "ax.set_title('FD001 training engine lifetimes')\n"
     "fig.tight_layout(); fig.savefig(config.FIGURES_DIR/'eda_lifetimes.png', dpi=150); plt.show()")
md("## 2. Variance check - which sensors carry information?\n"
   "A sensor that never changes cannot say anything about wear. We count distinct values per column.")
code("cols = ['op1','op2','op3'] + [f's{i}' for i in range(1,22)]\n"
     "stats = pd.DataFrame({'std': train[cols].std(), 'n_unique': train[cols].nunique()})\n"
     "stats['kept'] = stats.index.isin(config.SENSORS)\n"
     "display(stats.round(4))\n"
     "constant = set(stats.index[(stats.n_unique <= 2) & stats.index.str.startswith('s')])\n"
     "print('near-constant sensors found:', sorted(constant))\n"
     "expected = {f's{i}' for i in range(1,22)} - set(config.SENSORS)\n"
     "assert constant == expected, (constant, expected)\n"
     "print('OK: matches the sensors dropped in config.py')")
md("## 3. Correlation of each sensor with RUL (capped at 125)\nSensors with strong correlation are the useful ones.")
code("capped = data.add_rul(train, cap=config.RUL_CAP)\n"
     "corr = capped[config.SENSORS + ['rul']].corr()['rul'].drop('rul').sort_values()\n"
     "fig, ax = plt.subplots(figsize=(6,4.5)); ax.barh(corr.index, corr.values, color='C0')\n"
     "ax.set_xlabel('Pearson correlation with RUL'); ax.set_ylabel('Sensor')\n"
     "ax.set_title('Selected sensors vs RUL')\n"
     "fig.tight_layout(); fig.savefig(config.FIGURES_DIR/'eda_sensor_correlation.png', dpi=150); plt.show()\n"
     "corr.round(3)")
md("## 4. Sensor trajectories over an engine's life\nSelected sensors drift as the engine degrades; the drift is noisy, "
   "which is why a window of history helps.")
code("fig, axes = plt.subplots(2, 3, figsize=(12, 6))\n"
     "for ax, s in zip(axes.ravel(), ['s2','s4','s7','s11','s12','s15']):\n"
     "    for u in [1, 2, 3, 4, 5]:\n"
     "        g = train[train.unit == u]; ax.plot(g.cycle, g[s], lw=0.8, label=f'engine {u}')\n"
     "    ax.set_xlabel('Cycle'); ax.set_ylabel(f'Sensor {s}'); ax.set_title(s)\n"
     "axes[0,0].legend(fontsize=7)\nfig.suptitle('Sensor drift towards failure (5 engines)')\n"
     "fig.tight_layout(); fig.savefig(config.FIGURES_DIR/'eda_sensor_trajectories.png', dpi=150); plt.show()")
md("## 5. Why cap the RUL label at 125?\nEarly in life an engine shows no measurable wear, so the true RUL "
   "(e.g. 300 vs 200) is unknowable from sensors. Piecewise-linear labelling gives the model an achievable target.")
code("g = train[train.unit == 1]\nfig, ax = plt.subplots(figsize=(6,4))\n"
     "ax.plot(g.cycle, g.rul, label='Linear RUL'); ax.plot(g.cycle, g.rul.clip(upper=config.RUL_CAP), label=f'Capped at {config.RUL_CAP}')\n"
     "ax.set_xlabel('Cycle'); ax.set_ylabel('RUL (cycles)'); ax.set_title('RUL labelling (engine 1)'); ax.legend()\n"
     "fig.tight_layout(); fig.savefig(config.FIGURES_DIR/'eda_rul_cap.png', dpi=150); plt.show()")
md("## 6. Test set facts\nTest engines are cut off before failure; `RUL_FD001.txt` gives the true RUL at the cut-off.")
code("rul = data.load_rul(); tl = test.groupby('unit').cycle.max()\n"
     "print('test cycles per engine: min', tl.min(), 'max', tl.max())\n"
     "print('engines shorter than window', config.WINDOW, ':', int((tl < config.WINDOW).sum()))\n"
     "print('true RUL at cut-off: min', rul.min(), 'max', rul.max(), '| above cap:', int((rul > config.RUL_CAP).sum()))")
md("## 7. Pipeline shape check")
code("d = data.prepare_data()\n"
     "for k in ['X_train','y_train','X_val','y_val','X_test','y_test']: print(k, d[k].shape)\n"
     "print('train engines', len(d['train_units']), '| val engines', len(d['val_units']))\n"
     "print('train/val engine overlap:', set(d['train_units']) & set(d['val_units']))")
nbf.write(nb, 'notebooks/01_eda.ipynb')
