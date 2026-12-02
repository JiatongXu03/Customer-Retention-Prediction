"""Check the telecom final-test outputs."""
import json
from pathlib import Path

import pandas as pd


def validate(root: Path):
    destination = root / "outputs/weeks9_10"
    metrics = pd.read_csv(destination / "final_test_metrics.csv")
    predictions = pd.read_csv(destination / "final_test_predictions.csv")

    protocol = json.loads((root / "config/weeks9_10_final_protocol.json").read_text())
    expected = {"ibm", "iranian"}
    assert set(metrics.dataset) == expected
    assert set(predictions.dataset) == expected

    counts = {"ibm": 1409, "iranian": 629}
    for name in expected:
        row = metrics.loc[metrics.dataset.eq(name)].iloc[0]
        assert int(row.train_n) == (5634 if name == "ibm" else 2521)
        assert int(row.test_n) == counts[name]
        part = predictions.loc[predictions.dataset.eq(name)]
        assert len(part) == counts[name]
        assert set(part.model) == {"XGBoost"}
        assert int(row.candidate) == protocol["telecom"][name]["candidate"]
        assert part.p.between(0, 1).all()

    metadata = json.loads((destination / "run_metadata.json").read_text())
    assert metadata["final_test_evaluated"] is True
    assert metadata["retail_final_test_evaluated"] is False
    assert metadata["test_selection_repeated"] is False

    return {"passed": True, "datasets": len(metrics), "test_rows": len(predictions)}


if __name__ == "__main__":
    print(validate(Path(__file__).resolve().parent))
