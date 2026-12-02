"""Figures for the factor analysis and model results."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BLUE, ORANGE, AQUA, GRAY = '#257de0', '#f47230', '#00b894', '#9a9a9a'
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
TITLES = {'ibm': 'IBM telecom', 'iranian': 'Iranian churn', 'retail': 'Online Retail II'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': '#bdbdbd',
                     'axes.labelcolor': TEXT2, 'xtick.color': TEXT2, 'ytick.color': TEXT,
                     'axes.titleweight': 'bold', 'axes.titlesize': 10, 'axes.titlecolor': TEXT,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 220,
                     'savefig.bbox': 'tight', 'figure.facecolor': 'white'})
DIV = LinearSegmentedColormap.from_list('div', [BLUE, '#f2f2f2', ORANGE])


def forest(ax, labels, orv, lo, hi, title, xlim=None):
    yv = np.arange(len(labels))[::-1]
    col = [ORANGE if v > 1 and l > 1 else BLUE if v < 1 and h < 1 else GRAY for v, l, h in zip(orv, lo, hi)]
    ax.axvline(1, color='#8c8c8c', lw=1, ls='--', zorder=1)
    ax.hlines(yv, lo, hi, color=col, lw=2, zorder=2)
    ax.scatter(orv, yv, s=26, color=col, zorder=3)
    ax.set_xscale('log'); ax.set_yticks(yv, labels); ax.set_title(title, loc='left')
    ax.grid(axis='x', color=GRID, lw=.8); ax.tick_params(axis='y', length=0)
    ticks = [t for t in [0.1, 0.2, 0.3, 0.5, 1, 2, 3, 5] if (xlim is None or xlim[0] <= t <= xlim[1])]
    ax.set_xticks(ticks, [f'{t:g}' for t in ticks]); ax.minorticks_off()
    if xlim: ax.set_xlim(*xlim)


def fig_performance(root, out):
    s = pd.read_csv(root / 'outputs/weeks5_6/summary.csv')
    t = pd.read_csv(root / 'outputs/weeks9_10/final_test_metrics.csv')
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ds = ['ibm', 'iranian', 'retail']; x = np.arange(3); w = .26
    for k, (m, c, lab) in enumerate([('Prior / majority', '#cfcfcf', 'Prior baseline'),
                                     ('Logistic Regression', BLUE, 'Logistic Regression'),
                                     ('XGBoost (nested selection)', ORANGE, 'XGBoost')]):
        r = s.set_index(['dataset', 'model']).loc[[(d, m) for d in ds]]
        b = ax.bar(x + (k - 1) * w, r.average_precision_mean, w * .92, yerr=r.average_precision_std,
                   color=c, label=lab, error_kw=dict(ecolor='#555', lw=.8, capsize=2))
        for xi, v in zip(x + (k - 1) * w, r.average_precision_mean):
            ax.text(xi, v - .07, f'{v:.2f}', ha='center', fontsize=7.5, color=TEXT if k == 0 else 'white', fontweight='bold')
    ft = t.set_index('dataset').average_precision
    for i, d in enumerate(['ibm', 'iranian']):
        ax.scatter(i + w, ft[d], marker='D', s=46, color=TEXT, zorder=5, label='Final reserved test (frozen model)' if i == 0 else None)
    rf = root / 'outputs/weeks11_12_retail_final/retail_final_test_metrics.csv'
    if rf.exists():
        r = pd.read_csv(rf).set_index('model').loc['Logistic Regression']
        ax.scatter(2, r.average_precision, marker='D', s=46, color=TEXT, zorder=5)
        ax.annotate(f'test prevalence {r.positive_rate:.0%}\n(dev ≈ 52%)', (2, r.average_precision), (2.33, .36),
                    fontsize=7, color=TEXT2, arrowprops=dict(arrowstyle='-', color='#8c8c8c', lw=.7))
    ax.set_xticks(x, [TITLES[d] for d in ds]); ax.set_ylabel('Average precision'); ax.set_ylim(0, 1.05)
    ax.grid(axis='y', color=GRID); ax.set_axisbelow(True)
    ax.legend(ncol=4, frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(.5, 1.16))
    fig.savefig(out / 'fig1_model_performance.png'); plt.close(fig)


def fig_loadings(out):
    L = pd.read_csv(out / 'efa_loadings.csv')
    f = pd.read_csv(out / 'factor_odds_ratios.csv')
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 5), gridspec_kw={'width_ratios': [4, 4, 2.2], 'wspace': 1.25})
    for ax, d in zip(axes, ['ibm', 'iranian', 'retail']):
        names = f[f.dataset == d].factor.tolist()
        M = L[L.dataset == d].set_index('feature')[names]
        im = ax.imshow(M.to_numpy(), cmap=DIV, vmin=-1, vmax=1, aspect='auto')
        ax.set_yticks(range(len(M)), M.index, fontsize=8)
        ax.set_xticks(range(len(names)), names, fontsize=7.5, rotation=40, ha='left', rotation_mode='anchor')
        ax.xaxis.tick_top(); ax.tick_params(length=0)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.iat[i, j]
                if abs(v) >= .4:
                    ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7, color='white' if abs(v) > .75 else TEXT)
        for s in ax.spines.values(): s.set_visible(False)
        ax.set_xlabel(TITLES[d], fontweight='bold', color=TEXT, fontsize=10, labelpad=8)
    cb = fig.colorbar(im, ax=axes, shrink=.6, pad=.02); cb.set_label('Varimax loading', color=TEXT2); cb.outline.set_visible(False)
    fig.savefig(out / 'fig2_factor_loadings.png'); plt.close(fig)


def fig_factor_effects(out):
    f = pd.read_csv(out / 'factor_odds_ratios.csv')
    cv = pd.read_csv(out / 'factor_model_cv.csv').groupby('dataset').mean(numeric_only=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={'width_ratios': [2.3, 1], 'wspace': .45})
    lab = [f"{ {'ibm':'IBM','iranian':'Iranian','retail':'Retail'}[d]}: {n}" for d, n in zip(f.dataset, f.factor)]
    forest(a, lab, f.odds_ratio, f.ci_low, f.ci_high, 'Churn odds ratio per +1 SD of factor score (95% CI)', (0.18, 3))
    a.set_xlabel('◀ associated with staying        associated with leaving ▶', color=TEXT2)
    ds = ['ibm', 'iranian', 'retail']; x = np.arange(3)
    b.bar(x - .18, cv.loc[ds, 'factor_model_auc'], .34, color=AQUA, label='Factor model (2-4 factors)')
    b.bar(x + .18, cv.loc[ds, 'full_lr_auc'], .34, color=BLUE, label='Full logistic model')
    for xi, v in zip(np.r_[x - .18, x + .18], np.r_[cv.loc[ds, 'factor_model_auc'], cv.loc[ds, 'full_lr_auc']]):
        b.text(xi, v + .008, f'{v:.2f}', ha='center', fontsize=6.8, color=TEXT2)
    b.set_xticks(x, ['IBM', 'Iranian', 'Retail']); b.set_ylim(.5, 1); b.set_ylabel('Cross-validated ROC-AUC')
    b.set_title('Signal kept by the factors', loc='left'); b.grid(axis='y', color=GRID); b.set_axisbelow(True)
    b.legend(frameon=False, fontsize=7.5, loc='upper center', bbox_to_anchor=(.5, -.12), ncol=1)
    fig.savefig(out / 'fig3_factor_effects.png'); plt.close(fig)


def fig_drivers(out):
    d = pd.read_csv(out / 'driver_odds_ratios.csv')
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.2), gridspec_kw={'wspace': .95})
    for ax, ds in zip(axes, ['ibm', 'iranian', 'retail']):
        r = d[d.dataset == ds].assign(a=lambda t: t.z.abs()).nlargest(8, 'a').sort_values('log_odds_per_sd', ascending=False)
        forest(ax, r.feature, r.odds_ratio_per_sd, r.ci_low, r.ci_high, TITLES[ds], (0.15, 4))
        ax.set_xlabel('Churn odds ratio per +1 SD')
    fig.savefig(out / 'fig4_driver_odds_ratios.png'); plt.close(fig)


def fig_profiles(out):
    p = pd.read_csv(out / 'churn_rate_profiles.csv')
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), gridspec_kw={'wspace': .3})
    spec = {'ibm': (['Month-to-month', 'One year', 'Two year'], [ORANGE, BLUE, AQUA], 'Tenure band (months)', 'Churn rate'),
            'iranian': (['Complaint filed', 'No complaint'], [ORANGE, BLUE], 'Frequency-of-use quintile', 'Churn rate'),
            'retail': (['Recency 0-30d', 'Recency 31-90d', 'Recency 91-180d'], [BLUE, AQUA, ORANGE], 'Orders in the last 90 days', 'No repeat purchase in next 90d')}
    for ax, ds in zip(axes, ['ibm', 'iranian', 'retail']):
        series, cols, xl, yl = spec[ds]; q = p[p.dataset == ds]
        order = list(dict.fromkeys(q.x))
        for s, c in zip(series, cols):
            r = q[(q.series == s) & (q.n >= 20)].set_index('x').reindex(order)
            ax.plot(range(len(order)), r.rate, marker='o', ms=5, lw=2, color=c, label=s, mec='white', mew=1.2)
        ax.set_xticks(range(len(order)), order, fontsize=7.5); ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(TITLES[ds], loc='left'); ax.grid(axis='y', color=GRID)
        ax.legend(frameon=False, fontsize=7.5)
    fig.savefig(out / 'fig5_churn_profiles.png'); plt.close(fig)


def make_all(root: Path, out: Path):
    fig_performance(root, out); fig_loadings(out); fig_factor_effects(out); fig_drivers(out); fig_profiles(out)


if __name__ == '__main__':
    import sys
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('.')
    make_all(root, root / 'outputs/factor_analysis')
