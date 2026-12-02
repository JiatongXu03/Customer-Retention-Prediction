"""Telecom final test with the frozen XGBoost models."""
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb

from advanced_models import make_model
from baseline_utils import score, preprocessing
from audit_utils import load_telecom


def prepare_telecom(raw, name):
    if name == "ibm":
        y = raw.Churn.eq("Yes").astype(int).to_numpy()
        X = raw.drop(columns=["Churn", "customerID"]).copy()
        X["TotalCharges"] = pd.to_numeric(X.TotalCharges, errors="coerce")
        categorical = [c for c in X if c not in ["tenure", "MonthlyCharges", "TotalCharges"]]
    else:
        y = raw.Churn.astype(int).to_numpy()
        X = raw.drop(columns=["Churn", "Status", "Customer Value"]).copy()
        categorical = ["Complains", "Age Group", "Tariff Plan"]
    for column in categorical:
        X[column] = X[column].astype(str)
    return X, y, categorical


def run(root: Path):
    protocol = json.loads((root / "config/weeks9_10_final_protocol.json").read_text())
    tuning = json.loads((root / "config/weeks5_6_experiment.json").read_text())
    ibm, iranian = load_telecom(root)
    raw_by_name = {"ibm": ibm, "iranian": iranian}

    destination = root / "outputs/weeks9_10"
    destination.mkdir(parents=True, exist_ok=True)
    metric_rows = []
    predictions = []

    for name, raw in raw_by_name.items():
        X, y, categorical = prepare_telecom(raw, name)
        assignment = pd.read_csv(
            root / f"outputs/tables/{name}_split_assignments.csv",
            dtype={"group_id": str},
        )
        development = assignment.loc[assignment.split.eq("development")]
        reserved = assignment.loc[assignment.split.eq("reserved_test")]
        train_idx = development.row_index.to_numpy()
        test_idx = reserved.row_index.to_numpy()

        assert len(set(development.group_id)) and not set(development.row_index) & set(reserved.row_index)
        assert not set(development.group_id) & set(reserved.group_id)

        candidate = protocol["telecom"][name]["candidate"]
        model = make_model(X, categorical, tuning, candidate)
        model.fit(X.iloc[train_idx], y[train_idx])
        probability = model.predict_proba(X.iloc[test_idx])[:, 1].astype(float)

        assert np.isfinite(probability).all()
        assert ((probability >= 0) & (probability <= 1)).all()

        metric_rows.append({
            "dataset": name,
            "model": "XGBoost",
            "candidate": candidate,
            "probability_mode": "raw",
            "train_n": len(train_idx),
            "test_n": len(test_idx),
            **score(y[test_idx], probability),
        })
        predictions.extend(
            {
                "dataset": name,
                "model": "XGBoost",
                "candidate": candidate,
                "row_id": str(row_id),
                "y": int(y[row_id]),
                "p": float(prob),
            }
            for row_id, prob in zip(test_idx, probability)
        )

    pd.DataFrame(metric_rows).to_csv(destination / "final_test_metrics.csv", index=False)
    pd.DataFrame(predictions).to_csv(destination / "final_test_predictions.csv", index=False)

    inputs = [
        "config/study_design.json",
        "config/weeks5_6_experiment.json",
        "config/weeks9_10_final_protocol.json",
        "data/raw/ibm_telco.csv",
        "data/raw/iranian_churn.csv",
        "outputs/tables/ibm_split_assignments.csv",
        "outputs/tables/iranian_split_assignments.csv",
        "src/final_test.py",
    ]
    metadata = {
        "seed": protocol["seed"],
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "xgboost": xgb.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "final_test_evaluated": True,
        "retail_final_test_evaluated": False,
        "test_selection_repeated": False,
        "protocol": protocol,
        "input_sha256": {item: hashlib.sha256((root / item).read_bytes()).hexdigest() for item in inputs},
    }
    (destination / "run_metadata.json").write_text(json.dumps(metadata, indent=2))
    return destination
