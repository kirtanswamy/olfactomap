import numpy as np

from smell.evaluate import aggregate_fold_metrics, multilabel_metrics


def test_multilabel_metrics_document_topk_calibration_and_invalid_labels():
    truth = np.array(
        [
            [1, 0, 0],
            [0, 1, 0],
            [1, 0, 0],
            [0, 0, 0],
        ],
        dtype=np.int8,
    )
    probability = np.array(
        [
            [0.9, 0.2, 0.8],
            [0.3, 0.8, 0.7],
            [0.8, 0.1, 0.6],
            [0.2, 0.3, 0.4],
        ],
        dtype=np.float64,
    )
    result = multilabel_metrics(truth, probability, ["sweet", "floral", "unobserved"], support_reference=np.array([2, 1, 0]))
    assert result["macro"]["n_valid_labels"] == 2
    assert result["per_label"]["unobserved"]["valid"] is False
    assert result["per_label"]["unobserved"]["auroc"] is None
    assert result["precision_at_3"]["n_molecules"] == 4
    assert "positives in top" in result["precision_at_3"]["definition"]
    assert result["recall_at_5"]["n_molecules"] == 3
    assert "zero-positive" not in result["recall_at_5"]["definition"]
    assert 0 <= result["calibration"]["ece"] <= 1
    assert 0 <= result["calibration"]["brier_score"] <= 1


def test_fold_aggregation_preserves_invalid_fold_positions():
    base = {
        "macro": {"auroc": 0.8, "auprc": 0.6, "n_valid_labels": 1},
        "precision_at_3": {"value": 0.5},
        "recall_at_5": {"value": 0.7},
        "calibration": {"ece": 0.1, "brier_score": 0.2},
        "buckets": {
            name: {"auroc": None, "auprc": None, "n_valid_labels": 0}
            for name in ("head", "mid", "tail")
        },
        "per_label": {
            "sweet": {"valid": True, "auroc": 0.8, "auprc": 0.6, "support": 3, "bucket_support": 3},
        },
    }
    invalid = {
        **base,
        "macro": {"auroc": None, "auprc": None, "n_valid_labels": 0},
        "per_label": {
            "sweet": {"valid": False, "auroc": None, "auprc": None, "support": 0, "bucket_support": 3},
        },
    }
    aggregate = aggregate_fold_metrics([base, invalid], ["fold0", "fold1"])
    assert aggregate["metrics"]["macro_auroc"]["n_valid_folds"] == 1
    assert aggregate["per_label"]["sweet"]["auroc"]["fold_values"] == [0.8, None]
    assert aggregate["per_label"]["sweet"]["n_valid_folds"] == 1
