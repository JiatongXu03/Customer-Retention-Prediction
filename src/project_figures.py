"""Study design, final-test gains and retail calibration/drift figures."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from factor_figures import BLUE, ORANGE, AQUA, GRAY, TEXT, TEXT2, GRID, TITLES

YELLOW = '#f2a600'


def fig_design(out):
    fig, ax = plt.subplots(figsize=(10, 5.2)); ax.set_xlim(0, 100); ax.set_ylim(0, 52); ax.axis('off')
    cols = [
        ('1  Data & cohorts', ['IBM Telco 7,043 customers', 'Iranian 3,150 customers', 'Retail 1.07M invoice lines', '→ 14,987 customer snapshots'], '#eaf2fc'),
        ('2  Leakage-safe splits', ['Telecom: dev 80% / sealed test 20%', 'IBM 5 stratified folds', 'Iranian 5 profile-grouped folds', 'Retail forward-chained origins'], '#eaf2fc'),
        ('3  Models', ['Prior baseline', 'Logistic Regression', 'XGBoost, nested tuning', '(144 inner + 42 outer fits)'], '#eaf2fc'),
        ('4  Probability & time', ['Sigmoid / isotonic calibration', '(training-only, 84 metric rows)', 'Retail drift: PSI, SMD,', 'cohort retention error'], '#eaf2fc'),
        ('5  Frozen final test', ['IBM XGBoost cand. 0, Iranian cand. 3', 'Retail LR (raw) at Sep 2011', 'one-time evaluation on', '4,810 sealed rows'], '#fdeee6'),
        ('6  Retention factors', ['Varimax EFA → latent factors', 'Factor-churn odds ratios', 'Driver ORs + TreeSHAP', 'triangulation'], '#e6f7f3'),
    ]
    w, gap, h = 29, 4.5, 20
    for i, (title, lines, fc) in enumerate(cols):
        r, k = divmod(i, 3)
        x, y = 1 + k * (w + gap), 28.5 - r * 25
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec='#c9d6e3', lw=1))
        ax.text(x + 1.2, y + h - 1.3, title, fontsize=10, fontweight='bold', color=TEXT, va='top')
        for j, l in enumerate(lines):
            ax.text(x + 1.2, y + h - 6.3 - j * 3.4, l, fontsize=8.3, color=TEXT2, va='top')
        if k < 2:
            ax.annotate('', xy=(x + w + gap - .3, y + h / 2), xytext=(x + w + .6, y + h / 2), arrowprops=dict(arrowstyle='-|>', color='#8c8c8c', lw=1.3))
    ax.annotate('', xy=(1 + 14.5, 24.2), xytext=(1 + 2 * (w + gap) + 14.5, 28.2),
                arrowprops=dict(arrowstyle='-|>', color='#8c8c8c', lw=1.3, connectionstyle='arc3,rad=0.08'))
    ax.text(50, 0.3, 'All preprocessing, tuning and calibration fitted inside training partitions; independent validators reconciled every metric row.',
            ha='center', fontsize=7.8, color=TEXT2, style='italic')
    fig.savefig(out / 'fig0_study_design.png'); plt.close(fig)


def fig_gains(root, out):
    p = pd.read_csv(root / 'outputs/weeks9_10/final_test_predictions.csv')
    r = pd.read_csv(root / 'outputs/weeks11_12_retail_final/retail_final_test_predictions.csv')
    p = pd.concat([p, r[r.model == 'Logistic Regression']], ignore_index=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), gridspec_kw={'wspace': .3})
    for ax, d, c in zip(axes, ['ibm', 'iranian', 'retail'], [BLUE, ORANGE, AQUA]):
        g = p[p.dataset == d].sort_values('p', ascending=False)
        x = np.arange(1, len(g) + 1) / len(g); yv = g.y.cumsum().to_numpy() / g.y.sum()
        ax.plot(np.r_[0, x], np.r_[0, yv], color=c, lw=2, label='Frozen LR' if d == 'retail' else 'Frozen XGBoost')
        ax.plot([0, 1], [0, 1], color=GRAY, lw=1.2, ls='--', label='Random contact')
        k = int(np.ceil(.1 * len(g))); cap = g.y.iloc[:k].sum() / g.y.sum()
        ax.scatter([.1], [cap], s=40, color=TEXT, zorder=5)
        ax.annotate(f'Top 10% contacted\n→ {cap:.0%} of ' + ('non-returners' if d == 'retail' else 'churners'), (.1, cap), (.3, .1), fontsize=8, color=TEXT,
                    arrowprops=dict(arrowstyle='-', color='#8c8c8c', lw=.8))
        ax.set_title(f'{TITLES[d]} — sealed test (n={len(g):,})', loc='left', fontsize=9.5)
        ax.set_xlabel('Share of customers contacted (ranked by risk)'); ax.set_ylabel('Share of positives captured')
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1)); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        ax.grid(color=GRID); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.legend(frameon=False, fontsize=7.5, loc='center left', bbox_to_anchor=(.55, .38))
    fig.savefig(out / 'fig_final_test_gains.png'); plt.close(fig)


def fig_retail(root, out):
    f = pd.read_csv(root / 'outputs/weeks7_8/fold_metrics.csv')
    c = pd.read_csv(root / 'outputs/weeks7_8/retail_cohorts.csv')
    d = pd.read_csv(root / 'outputs/weeks7_8/retail_feature_drift.csv')
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={'width_ratios': [1.15, 1], 'wspace': .55})
    lab = lambda s: pd.to_datetime(s).strftime('%b %Y')
    c['lab'] = c.cutoff.map(lab)
    a.plot(c.lab, c.retention_rate, color=TEXT, lw=2.2, marker='o', ms=6, label='Observed retention')
    r = f[(f.dataset == 'retail') & (f.base_model == 'Logistic Regression')].copy(); r['lab'] = r.fold.map(lab)
    for m, col, ls in [('raw', BLUE, '-'), ('sigmoid', ORANGE, '--'), ('isotonic', YELLOW, ':')]:
        q = r[r.method == m]
        a.plot(q.lab, q.predicted_retention, color=col, lw=2, ls=ls, marker='o', ms=4, label=f'Predicted, {m}')
    a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0)); a.set_ylim(.3, .75); a.grid(axis='y', color=GRID)
    a.set_title('Retail cohort retention: observed vs predicted (LR)', loc='left'); a.legend(frameon=False, fontsize=7.5, ncol=2, loc='upper center', bbox_to_anchor=(.5, -.12))
    a.annotate('Dec 2010: raw +20 pp,\ncalibrated +31 pp', ('Dec 2010', .58), (2.6, .66), fontsize=7.5, color=TEXT2,
               arrowprops=dict(arrowstyle='-', color='#8c8c8c', lw=.8))
    q = d[d.reference == 'first_origin'].copy(); q['lab'] = q.cutoff.map(lab)
    names = {'recency_days': 'Recency', 'frequency_180d': 'Orders 180d', 'gross_spend_180d': 'Gross spend',
             'unique_products_180d': 'Distinct products', 'frequency_recent90d': 'Orders recent 90d',
             'frequency_previous90d': 'Orders previous 90d', 'observed_purchase_span_days': 'Purchase span'}
    M = q.pivot(index='feature', columns='lab', values='psi').reindex(list(names)).rename(index=names)
    M = M[[lab(x) for x in sorted(q.cutoff.unique())]]
    im = b.imshow(M.to_numpy(), cmap=matplotlib.colors.LinearSegmentedColormap.from_list('s', ['#f7f9fc', '#9cc3ef', BLUE, '#0b3f7a']), vmin=0, vmax=.4, aspect='auto')
    b.set_yticks(range(len(M)), M.index, fontsize=8); b.set_xticks(range(M.shape[1]), M.columns, fontsize=8); b.tick_params(length=0)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.iat[i, j]; b.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7.2, color='white' if v > .2 else TEXT)
    for s in b.spines.values(): s.set_visible(False)
    b.set_title('Feature drift vs Jun 2010 (PSI)', loc='left')
    cb = fig.colorbar(im, ax=b, shrink=.85, pad=.03); cb.outline.set_visible(False); cb.set_label('PSI', color=TEXT2)
    fig.savefig(out / 'fig_retail_calibration_drift.png'); plt.close(fig)


def make_all(root: Path, out: Path):
    fig_design(out); fig_gains(root, out); fig_retail(root, out)


if __name__ == '__main__':
    import sys
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('.')
    make_all(root, root / 'outputs/factor_analysis')
