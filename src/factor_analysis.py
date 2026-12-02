"""Factor analysis of churn drivers on development data."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

SEED = 5920

FACTOR_NAMES = {
    'ibm': ['Relationship depth', 'Basic / no-internet plan', 'Premium fiber pricing', 'Manual payment'],
    'iranian': ['Usage intensity', 'Spend tier', 'Contractual tariff', 'Service friction'],
    'retail': ['Recent activity', 'Sustained engagement'],
}

# Near-duplicate columns dropped from the per-feature driver model (kept for EFA).
DRIVER_EXCLUDE = {
    'ibm': ['Total charges (log)', 'Monthly charges'],
    'iranian': ['Seconds of use (log)'],
    'retail': ['Orders, last 180d (log)'],
}


def load_development(root):
    folds = pd.read_csv(root / 'outputs/tables/telecom_development_fold_assignments.csv', dtype={'group_id': str})
    out = {}

    raw = pd.read_csv(root / 'data/raw/ibm_telco.csv')
    f = folds[folds.dataset.eq('ibm')]
    d = raw.loc[f.row_index.to_numpy()].reset_index(drop=True)
    yes = lambda c: d[c].eq('Yes').astype(float)
    X = pd.DataFrame({
        'Tenure (months)': d.tenure.astype(float),
        'Monthly charges': d.MonthlyCharges.astype(float),
        'Total charges (log)': np.log1p(pd.to_numeric(d.TotalCharges, errors='coerce').fillna(0)),
        'Contract length (0/1/2 yr)': d.Contract.map({'Month-to-month': 0, 'One year': 1, 'Two year': 2}).astype(float),
        'Fiber optic internet': d.InternetService.eq('Fiber optic').astype(float),
        'No internet service': d.InternetService.eq('No').astype(float),
        'Online security': yes('OnlineSecurity'), 'Tech support': yes('TechSupport'),
        'Online backup': yes('OnlineBackup'), 'Device protection': yes('DeviceProtection'),
        'Streaming TV': yes('StreamingTV'), 'Streaming movies': yes('StreamingMovies'),
        'Multiple lines': yes('MultipleLines'),
        'Electronic check': d.PaymentMethod.eq('Electronic check').astype(float),
        'Automatic payment': d.PaymentMethod.str.contains('automatic').astype(float),
        'Paperless billing': yes('PaperlessBilling'),
        'Senior citizen': d.SeniorCitizen.astype(float),
        'Partner': yes('Partner'), 'Dependents': yes('Dependents'),
    })
    out['ibm'] = (X, d.Churn.eq('Yes').astype(int).to_numpy(), f.group_id.to_numpy(), f.validation_fold.to_numpy())

    raw = pd.read_csv(root / 'data/raw/iranian_churn.csv')
    f = folds[folds.dataset.eq('iranian')]
    d = raw.loc[f.row_index.to_numpy()].reset_index(drop=True)
    X = pd.DataFrame({
        'Call failures': d['Call  Failure'].astype(float),
        'Complaint filed': d['Complains'].astype(float),
        'Subscription length': d['Subscription  Length'].astype(float),
        'Charge amount': d['Charge  Amount'].astype(float),
        'Seconds of use (log)': np.log1p(d['Seconds of Use']),
        'Frequency of use (log)': np.log1p(d['Frequency of use']),
        'Frequency of SMS (log)': np.log1p(d['Frequency of SMS']),
        'Distinct numbers called (log)': np.log1p(d['Distinct Called Numbers']),
        'Contractual tariff plan': d['Tariff Plan'].eq(2).astype(float),
        'Age': d['Age'].astype(float),
    })
    out['iranian'] = (X, d.Churn.astype(int).to_numpy(), f.group_id.to_numpy(), f.validation_fold.to_numpy())

    d = pd.read_csv(root / 'data/processed/retail_development_snapshots.csv.gz')
    lg = lambda c: np.log1p(d[c].astype(float))
    X = pd.DataFrame({
        'Recency (days)': d.recency_days.astype(float),
        'Orders, last 180d (log)': lg('frequency_180d'),
        'Orders, recent 90d (log)': lg('frequency_recent90d'),
        'Orders, previous 90d (log)': lg('frequency_previous90d'),
        'Gross spend (log)': lg('gross_spend_180d'),
        'Distinct products (log)': lg('unique_products_180d'),
        'Purchase span (days)': d.observed_purchase_span_days.astype(float),
    })
    origin = pd.factorize(d.cutoff, sort=True)[0]
    out['retail'] = (X, d.churn_proxy_90d.astype(int).to_numpy(), d.customer_id.astype(str).to_numpy(), origin)
    return out


def logit_cluster_se(Z, y, clusters):
    """Logistic regression coefficients with cluster-robust standard errors."""
    m = LogisticRegression(C=1e6, max_iter=5000).fit(Z, y)
    Xd = np.column_stack([np.ones(len(Z)), Z])
    beta = np.r_[m.intercept_, m.coef_[0]]
    p = 1 / (1 + np.exp(-Xd @ beta))
    bread = np.linalg.pinv((Xd * (p * (1 - p))[:, None]).T @ Xd)
    g = pd.DataFrame(Xd * (y - p)[:, None]).groupby(np.asarray(clusters)).sum().to_numpy()
    meat = g.T @ g * len(g) / max(len(g) - 1, 1)
    se = np.sqrt(np.diag(bread @ meat @ bread))
    return beta[1:], se[1:]


def fit_efa(Xs):
    eigen = np.linalg.eigvalsh(np.corrcoef(Xs, rowvar=False))[::-1]
    k = int(max(2, (eigen > 1).sum()))
    fa = FactorAnalysis(n_components=k, rotation='varimax', random_state=SEED).fit(Xs)
    L = fa.components_.T
    signs = np.sign(L[np.abs(L).argmax(0), range(k)])
    order = np.argsort(-((L * signs) ** 2).sum(0))
    scores = fa.transform(Xs)[:, order] * signs[order]
    return (L * signs)[:, order], scores, eigen


def cv_auc(X, y, folds, dataset, k):
    if dataset == 'retail':
        splits = [(folds < o, folds == o, o) for o in range(1, folds.max() + 1)]
    else:
        splits = [(folds != f, folds == f, f) for f in np.unique(folds)]
    rows = []
    for tr, va, f in splits:
        sc = StandardScaler().fit(X[tr])
        A, B = sc.transform(X[tr]), sc.transform(X[va])
        fa = FactorAnalysis(n_components=k, rotation='varimax', random_state=SEED).fit(A)
        pf = LogisticRegression(max_iter=3000).fit(fa.transform(A), y[tr]).predict_proba(fa.transform(B))[:, 1]
        px = LogisticRegression(max_iter=3000).fit(A, y[tr]).predict_proba(B)[:, 1]
        rows.append({'dataset': dataset, 'fold': int(f),
                     'factor_model_auc': roc_auc_score(y[va], pf), 'factor_model_ap': average_precision_score(y[va], pf),
                     'full_lr_auc': roc_auc_score(y[va], px), 'full_lr_ap': average_precision_score(y[va], px)})
    return rows


def odds_rows(b, se):
    return {'odds_ratio': np.exp(b), 'ci_low': np.exp(b - 1.96 * se), 'ci_high': np.exp(b + 1.96 * se)}


def run(root, out, factor_names=FACTOR_NAMES):
    out.mkdir(parents=True, exist_ok=True)
    data = load_development(root)
    loadings, factors, drivers, cv, eigen_rows = [], [], [], [], []
    for name, (X, y, clusters, folds) in data.items():
        cols = list(X.columns)
        Xs = StandardScaler().fit_transform(X.to_numpy(float))
        L, scores, eigen = fit_efa(Xs)
        k = L.shape[1]
        names = factor_names.get(name, [f'F{i + 1}' for i in range(k)])
        eigen_rows += [{'dataset': name, 'component': i + 1, 'eigenvalue': e} for i, e in enumerate(eigen)]
        communality = (L ** 2).sum(1)
        loadings += [{'dataset': name, 'feature': c, 'communality': communality[j], **dict(zip(names, L[j]))}
                     for j, c in enumerate(cols)]

        b, se = logit_cluster_se(StandardScaler().fit_transform(scores), y, clusters)
        factors += [{'dataset': name, 'factor': names[i], 'variance_share': (L[:, i] ** 2).sum() / len(cols),
                     'log_odds': b[i], 'se': se[i], **odds_rows(b[i], se[i])} for i in range(k)]

        keep = [c for c in cols if c not in DRIVER_EXCLUDE[name]]
        Xd = StandardScaler().fit_transform(X[keep].to_numpy(float))
        vif = np.diag(np.linalg.inv(np.corrcoef(Xd, rowvar=False)))
        b, se = logit_cluster_se(Xd, y, clusters)
        drivers += [{'dataset': name, 'feature': c, 'log_odds_per_sd': b[j], 'se': se[j],
                     'odds_ratio_per_sd': np.exp(b[j]), 'ci_low': np.exp(b[j] - 1.96 * se[j]),
                     'ci_high': np.exp(b[j] + 1.96 * se[j]), 'z': b[j] / se[j], 'vif': vif[j]}
                    for j, c in enumerate(keep)]

        cv += cv_auc(X.to_numpy(float), y, folds, name, k)

    pd.DataFrame(loadings).to_csv(out / 'efa_loadings.csv', index=False)
    pd.DataFrame(factors).to_csv(out / 'factor_odds_ratios.csv', index=False)
    pd.DataFrame(drivers).to_csv(out / 'driver_odds_ratios.csv', index=False)
    pd.DataFrame(cv).to_csv(out / 'factor_model_cv.csv', index=False)
    pd.DataFrame(eigen_rows).to_csv(out / 'efa_eigenvalues.csv', index=False)
    churn_profiles(data, out)
    shap_summary(root, out)


def rate_rows(dataset, x, series, y):
    frame = pd.DataFrame({'x': x, 'series': series, 'y': y})
    return [{'dataset': dataset, 'x': a, 'series': s, 'n': len(g), 'rate': g.y.mean()}
            for (a, s), g in frame.groupby(['x', 'series'], observed=True)]


def churn_profiles(data, out):
    X, y, _, _ = data['ibm']
    tenure = pd.cut(X['Tenure (months)'], [-1, 6, 12, 24, 36, 48, 60, 72],
                    labels=['0-6', '7-12', '13-24', '25-36', '37-48', '49-60', '61-72'])
    contract = X['Contract length (0/1/2 yr)'].map({0: 'Month-to-month', 1: 'One year', 2: 'Two year'})
    rows = rate_rows('ibm', tenure, contract, y)

    X, y, _, _ = data['iranian']
    usage = pd.qcut(X['Frequency of use (log)'].rank(method='first'), 5, labels=['Q1 (low)', 'Q2', 'Q3', 'Q4', 'Q5 (high)'])
    complaint = X['Complaint filed'].map({0: 'No complaint', 1: 'Complaint filed'})
    rows += rate_rows('iranian', usage, complaint, y)

    X, y, _, _ = data['retail']
    orders = np.expm1(X['Orders, recent 90d (log)']).round().clip(upper=5).astype(int).map(lambda v: '5+' if v >= 5 else str(v))
    recency = pd.cut(X['Recency (days)'], [-1, 30, 90, 181], labels=['Recency 0-30d', 'Recency 31-90d', 'Recency 91-180d'])
    rows += rate_rows('retail', orders, recency, y)
    pd.DataFrame(rows).to_csv(out / 'churn_rate_profiles.csv', index=False)


def shap_summary(root, out):
    """Sum one-hot SHAP columns back to their source feature."""
    s = pd.read_csv(root / 'outputs/weeks5_6/shap_importance.csv')
    s['source'] = s.feature.str.replace(r'^(numeric|categorical)__(missingindicator_)?', '', regex=True)
    categorical = {
        'ibm': ['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines', 'InternetService',
                'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
                'Contract', 'PaperlessBilling', 'PaymentMethod'],
        'iranian': ['Complains', 'Age Group', 'Tariff Plan'],
        'retail': [],
    }

    def base(r):
        return next((c for c in sorted(categorical[r.dataset], key=len, reverse=True) if r.source.startswith(c + '_')), r.source)

    s['source'] = s.apply(base, axis=1)
    agg = (s.groupby(['dataset', 'fold', 'source']).mean_absolute_shap.sum()
           .groupby(['dataset', 'source']).agg(['mean', 'std']).reset_index()
           .rename(columns={'mean': 'mean_abs_shap', 'std': 'fold_std'}))
    agg['share'] = agg.mean_abs_shap / agg.groupby('dataset').mean_abs_shap.transform('sum')
    agg.sort_values(['dataset', 'mean_abs_shap'], ascending=[True, False]).to_csv(out / 'shap_by_source_feature.csv', index=False)


if __name__ == '__main__':
    import sys
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('.')
    run(root, root / 'outputs/factor_analysis')
