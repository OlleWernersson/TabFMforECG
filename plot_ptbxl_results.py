from pathlib import Path
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INPUT = 'data/ptbxl_latent32_vs_full37_10seed_summary.csv'
OUTPUT = 'plots/ptbxl_macro_auroc'
TASKS = [('diagnostic', '(a) diag.'), ('subdiag', '(b) sub-diag.'), ('superdiag', '(c) super-diag.'), ('all', '(d) all'), ('form', '(e) form'), ('rhythm', '(f) rhythm')]
MODELS = [('logreg', 'LogReg', '#0072B2'), ('xgboost', 'XGBoost', '#E69F00'), ('tabpfn3', 'TabPFN-3', '#009E73'), ('tabfm_n2', 'TabFM', '#D55E00')]
SOURCES = [('ptbxl', 'PTB-XL', '..'), ('mimic', 'MIMIC', '///')]
REPS = [('latent32', '32D', 0.45), ('full37', '37D', 0.0)]
BASELINES = [
    ('3DFMM$_{\\mathrm{ecg}}$\nSantamónica et al.', '#A6A6A6', '..', ['0.883', '0.894', '0.936', '0.891', '0.910', '0.948']),
    ('CODE-II\nAbreu et al.', '#666666', '///', ['0.9399', '0.9336', '0.9343', None, '0.8932', '0.9691']),
]
plt.rcParams.update({'font.size': 8.5, 'axes.labelsize': 8.5, 'axes.titlesize': 10.5, 'xtick.labelsize': 8, 'ytick.labelsize': 7.4, 'axes.linewidth': 0.8, 'hatch.linewidth': 0.9, 'pdf.fonttype': 42, 'ps.fonttype': 42})

def plot_panel(ax, df, level, title, panel_index):
    y, ticks, tick_labels = 0.0, [], []
    for model, model_label, color in MODELS:
        model_positions = []
        for source, source_label, hatch in SOURCES:
            source_positions = []
            for rep, rep_label, blend in REPS:
                match = df[(df.level == level) & (df.source == source) & (df.representation == rep) & (df.model == model)].iloc[0]
                mean, std = match.roc_auc_mean, match.roc_auc_std
                face = (1 - blend) * np.array(mcolors.to_rgb(color)) + blend
                ax.barh(y, mean, xerr=std, height=0.13, color=face, edgecolor='black', linewidth=0.6, hatch=hatch, ecolor='black', capsize=1.5, error_kw={'elinewidth': 0.65, 'capthick': 0.65}, zorder=3)
                ax.text(1.012, y + (0.014 if rep == 'full37' else -0.014), f'{mean:.3f}({std * 1000:.0f})', ha='left', va='center', fontsize=7, color='black', zorder=4)
                ticks.append(y)
                tick_labels.append(rep_label)
                source_positions.append(y)
                model_positions.append(y)
                y += 0.13
            if panel_index in (0, 3):
                ax.text(-0.105, np.mean(source_positions), source_label, transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=7, clip_on=False)
            if source == 'ptbxl':
                y += 0.085
        if panel_index in (0, 3):
            ax.text(-0.31, np.mean(model_positions), model_label, transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=7.6, fontweight='bold', clip_on=False)
        y += 0.24
    y += 0.30
    reference_positions = []
    for label, color, hatch, values in BASELINES:
        value = values[panel_index]
        if value is not None:
            ax.barh(y, float(value), height=0.13, color=color, edgecolor='black', linewidth=0.6, hatch=hatch, zorder=3)
        ax.text(1.012, y, value if value is not None else 'not reported', ha='left', va='center', fontsize=7 if value is not None else 6.2, color='black' if value is not None else '0.45', zorder=4)
        ticks.append(y)
        tick_labels.append(label)
        reference_positions.append(y)
        y += 0.31
    if panel_index in (0, 3):
        ax.text(-0.31, np.mean(reference_positions), 'Baseline', transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=7.6, fontweight='bold', clip_on=False)
    ax.set_yticks(ticks, tick_labels if panel_index in (0, 3) else [''] * len(ticks))
    if panel_index in (0, 3):
        for label in ax.get_yticklabels():
            if label.get_text() in ('32D', '37D'):
                label.set_fontsize(6.6)
            elif '\n' in label.get_text():
                label.set_fontsize(6.4)
                label.set_linespacing(0.92)
    else:
        ax.tick_params(axis='y', length=0)
    ax.set_title(title, pad=5)
    ax.set_ylim(-0.10, y + 0.04)
    ax.set_xlim(0.75, 1.075)
    ax.set_xticks([0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
    ax.grid(axis='x', linewidth=0.4, alpha=0.22, zorder=0)
    ax.axvline(1.00, color='0.72', linewidth=0.6, zorder=1)
    ax.spines[['top', 'right']].set_visible(False)

summary = pd.read_csv(INPUT)
fig, axes = plt.subplots(2, 3, figsize=(12.8, 6.9), sharex=True)
for i, ((level, title), ax) in enumerate(zip(TASKS, axes.flat)):
    plot_panel(ax, summary, level, title, i)
for ax in axes[1]:
    ax.set_xlabel('Macro-AUROC')
fig.subplots_adjust(left=0.195, right=0.99, bottom=0.09, top=0.965, wspace=0.22, hspace=0.27)
Path(OUTPUT).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(f'{OUTPUT}.png', dpi=300, bbox_inches='tight')
fig.savefig(f'{OUTPUT}.pdf', bbox_inches='tight')
plt.close(fig)
