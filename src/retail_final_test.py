"""Retail final test at the 2011-09-01 cutoff using the frozen raw Logistic Regression."""
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from baseline_utils import RETAIL_FEATURES, baseline_models, retail_features, score

TEST_CUTOFF = '2011-09-01'


def load_valid(root: Path):
    v = pd.read_csv(root / 'data/processed/retail_valid_purchases.csv.gz', parse_dates=['invoice_date'])
    v['customer_id'] = v.customer_id.astype(int)
    return v


def run(root: Path):
    cfg = json.loads((root / 'config/study_design.json').read_text())['retail']
    assert cfg['reserved_test_cutoff'] == TEST_CUTOFF
    valid = load_valid(root)
    test_t = pd.Timestamp(TEST_CUTOFF)
    label_end = test_t + pd.Timedelta(days=cfg['primary_horizon_days'])
    assert valid.invoice_date.max() >= label_end, 'label window not fully observed'

    train = pd.concat([retail_features(valid, t) for t in cfg['rolling_development_cutoffs']], ignore_index=True)
    test = retail_features(valid, TEST_CUTOFF)
    assert pd.to_datetime(train.label_end_exclusive).max() <= test_t
    assert pd.to_datetime(test.label_end_exclusive).iloc[0] == label_end

    # Rebuilt training data must match the saved development snapshots.
    saved = pd.read_csv(root / 'data/processed/retail_development_snapshots.csv.gz')
    key = ['customer_id', 'cutoff']
    a = train.assign(customer_id=train.customer_id.astype(int)).sort_values(key).reset_index(drop=True)
    b = saved.sort_values(key).reset_index(drop=True)
    assert len(a) == len(b) and (a[key].astype(str).to_numpy() == b[key].astype(str).to_numpy()).all()
    assert np.allclose(a[RETAIL_FEATURES].to_numpy(float), b[RETAIL_FEATURES].to_numpy(float))
    assert (a.churn_proxy_90d.to_numpy() == b.churn_proxy_90d.to_numpy()).all()

    Xtr, ytr = train[RETAIL_FEATURES], train.churn_proxy_90d.to_numpy()
    Xte, yte = test[RETAIL_FEATURES], test.churn_proxy_90d.to_numpy()
    out = root / 'outputs/weeks11_12_retail_final'
    out.mkdir(parents=True, exist_ok=True)
    rows, preds = [], []
    for name, model in baseline_models(Xtr, [], log_numeric=True).items():
        model.fit(Xtr, ytr)
        p = model.predict_proba(Xte)[:, 1].astype(float)
        assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
        rows.append({'dataset': 'retail', 'model': name, 'probability_mode': 'raw', 'test_cutoff': TEST_CUTOFF,
                     'train_n': len(train), 'train_unique_customers': train.customer_id.nunique(), 'test_n': len(test),
                     'test_customers_seen_in_training': int(test.customer_id.isin(train.customer_id).sum()),
                     **score(yte, p, rankable=name == 'Logistic Regression')})
        preds += [{'dataset': 'retail', 'model': name, 'customer_id': int(c), 'y': int(y), 'p': float(q)}
                  for c, y, q in zip(test.customer_id, yte, p)]
        if name == 'Logistic Regression':
            coef = pd.DataFrame({'feature': model.named_steps['prepare'].get_feature_names_out(),
                                 'coefficient': model.named_steps['model'].coef_[0]})
            coef.to_csv(out / 'retail_final_lr_coefficients.csv', index=False)
    pd.DataFrame(rows).to_csv(out / 'retail_final_test_metrics.csv', index=False)
    pd.DataFrame(preds).to_csv(out / 'retail_final_test_predictions.csv', index=False)
    inputs = ['config/study_design.json', 'data/processed/retail_valid_purchases.csv.gz',
              'data/processed/retail_development_snapshots.csv.gz', 'src/baseline_utils.py', 'src/retail_final_test.py']
    meta = {'test_cutoff': TEST_CUTOFF, 'label_window_end_exclusive': label_end.isoformat(),
            'source_data_end': valid.invoice_date.max().isoformat(), 'frozen_model': 'Logistic Regression (raw)',
            'train_cutoffs': cfg['rolling_development_cutoffs'], 'retail_final_test_evaluated': True,
            'test_selection_repeated': False, 'development_snapshots_reproduced': True,
            'python': platform.python_version(), 'sklearn': sklearn.__version__, 'pandas': pd.__version__, 'numpy': np.__version__,
            'input_sha256': {i: hashlib.sha256((root / i).read_bytes()).hexdigest() for i in inputs}}
    (out / 'run_metadata.json').write_text(json.dumps(meta, indent=2))
    return out
