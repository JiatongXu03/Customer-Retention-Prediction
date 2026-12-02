"""Recompute retail final-test metrics from saved predictions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss


def validate(root: Path):
    out = root / "outputs/weeks11_12_retail_final"
    m = pd.read_csv(out / "retail_final_test_metrics.csv").set_index("model")
    p = pd.read_csv(out / "retail_final_test_predictions.csv")
    meta = json.loads((out / "run_metadata.json").read_text())
    assert meta["retail_final_test_evaluated"] is True and meta["test_selection_repeated"] is False
    assert meta["test_cutoff"] == "2011-09-01" and meta["label_window_end_exclusive"] <= meta["source_data_end"]
    for name, g in p.groupby("model"):
        row = m.loc[name]
        assert len(g) == int(row.test_n) and g.customer_id.is_unique and g.p.between(0, 1).all()
        assert np.isclose(g.y.mean(), row.positive_rate)
        assert np.isclose(brier_score_loss(g.y, g.p), row.brier)
        assert np.isclose(log_loss(g.y, g.p, labels=[0, 1]), row.log_loss)
        if name == "Logistic Regression":
            assert np.isclose(roc_auc_score(g.y, g.p), row.roc_auc)
            assert np.isclose(average_precision_score(g.y, g.p), row.average_precision)
    return {"passed": True, "test_rows": int(m.test_n.iloc[0]), "models": len(m)}


if __name__ == "__main__":
    print(validate(Path(__file__).resolve().parent))
