"""Multi-label predictive and calibration metrics with explicit validity counts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """Uniform-width ECE over all molecule-label entries (including negatives)."""
    if n_bins < 1:
        raise ValueError("n_bins must be at least one.")
    truth = np.asarray(y_true, dtype=np.float64).ravel()
    probability = np.asarray(y_prob, dtype=np.float64).ravel()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for index in range(n_bins):
        mask = (probability >= edges[index]) & (
            probability <= edges[index + 1] if index == n_bins - 1 else probability < edges[index + 1]
        )
        if mask.any():
            ece += float(mask.mean()) * abs(float(truth[mask].mean()) - float(probability[mask].mean()))
    return float(ece)


def multilabel_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, labels: list[str],
    ece_bins: int = 15,
    support_reference: np.ndarray | None = None,
) -> dict:
    y_true = np.asarray(y_true, dtype=np.int8)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if y_true.ndim != 2 or y_true.shape != y_prob.shape:
        raise ValueError(f"Shape mismatch: targets={y_true.shape}, predictions={y_prob.shape}")
    if y_true.shape[1] != len(labels):
        raise ValueError("Label count does not match prediction columns.")
    if not np.isfinite(y_prob).all() or (y_prob < 0).any() or (y_prob > 1).any():
        raise ValueError("Predictions must be finite probabilities in [0, 1].")
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Targets must be binary 0/1 values.")

    if support_reference is None:
        bucket_supports = y_true.sum(axis=0)
    else:
        bucket_supports = np.asarray(support_reference, dtype=np.int64)
        if bucket_supports.shape != (len(labels),) or (bucket_supports < 0).any():
            raise ValueError("support_reference must contain one non-negative full-dataset support per label.")
    per_label: dict[str, dict] = {}
    valid_rows: list[dict] = []
    for index, label in enumerate(labels):
        target = y_true[:, index]
        support = int(target.sum())
        negatives = int(len(target) - support)
        if support == 0 or negatives == 0:
            per_label[label] = {
                "support": support, "bucket_support": int(bucket_supports[index]), "negative_support": negatives,
                "auroc": None, "auprc": None,
                "valid": False,
                "invalid_reason": "single_class_in_evaluation_fold",
            }
            continue
        row = {
            "support": support, "bucket_support": int(bucket_supports[index]), "negative_support": negatives,
            "auroc": float(roc_auc_score(target, y_prob[:, index])),
            "auprc": float(average_precision_score(target, y_prob[:, index])),
            "valid": True,
            "invalid_reason": None,
        }
        per_label[label] = row
        valid_rows.append(row)

    def aggregate(rows: list[dict]) -> dict:
        if not rows:
            return {"n_valid_labels": 0, "auroc": None, "auprc": None}
        return {
            "n_valid_labels": len(rows),
            "auroc": float(np.mean([row["auroc"] for row in rows])),
            "auprc": float(np.mean([row["auprc"] for row in rows])),
        }

    buckets = {
        "head": aggregate([r for r in valid_rows if r["bucket_support"] > 200]),
        "mid": aggregate([r for r in valid_rows if 50 <= r["bucket_support"] <= 200]),
        "tail": aggregate([r for r in valid_rows if 20 <= r["bucket_support"] < 50]),
    }
    k3, k5 = min(3, y_true.shape[1]), min(5, y_true.shape[1])
    top3 = np.argpartition(-y_prob, kth=k3 - 1, axis=1)[:, :k3]
    top5 = np.argpartition(-y_prob, kth=k5 - 1, axis=1)[:, :k5]
    precision_values = np.asarray([y_true[row, cols].sum() / k3 for row, cols in enumerate(top3)])
    positive_per_row = y_true.sum(axis=1)
    recall_valid = positive_per_row > 0
    recall_values = np.asarray([
        y_true[row, top5[row]].sum() / positive_per_row[row]
        for row in range(len(y_true)) if recall_valid[row]
    ], dtype=np.float64)
    return {
        "macro": aggregate(valid_rows),
        "buckets": buckets,
        "precision_at_3": {
            "value": float(precision_values.mean()),
            "definition": "mean over molecules of positives in top min(3,n_labels), divided by k",
            "n_molecules": int(len(y_true)),
        },
        "recall_at_5": {
            "value": float(recall_values.mean()) if len(recall_values) else None,
            "definition": "mean over molecules with at least one positive label of positives in top min(5,n_labels), divided by all positive labels for that molecule",
            "n_molecules": int(recall_valid.sum()),
        },
        "calibration": {
            "ece": expected_calibration_error(y_true, y_prob, ece_bins),
            "ece_method": f"uniform-width bins; {ece_bins} bins; flattened molecule-label entries",
            "brier_score": float(np.mean((y_prob - y_true) ** 2)),
            "n_probability_entries": int(y_true.size),
        },
        "per_label": per_label,
    }


def aggregate_fold_metrics(fold_metrics: list[dict], fold_ids: list[str] | None = None) -> dict:
    """Aggregate scalar fold metrics without silently counting invalid folds as zero."""
    if not fold_metrics:
        raise ValueError("At least one fold report is required.")
    fold_ids = fold_ids or [str(i) for i in range(len(fold_metrics))]
    if len(fold_ids) != len(fold_metrics):
        raise ValueError("fold_ids length must match fold_metrics.")

    def summary(values: list[float | None]) -> dict:
        valid = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
        return {
            "mean": float(valid.mean()) if valid.size else None,
            "std": float(valid.std(ddof=1)) if valid.size > 1 else (0.0 if valid.size == 1 else None),
            "n_valid_folds": int(valid.size),
            "fold_values": values,
        }

    paths = {
        "macro_auroc": [m["macro"]["auroc"] for m in fold_metrics],
        "macro_auprc": [m["macro"]["auprc"] for m in fold_metrics],
        "precision_at_3": [m["precision_at_3"]["value"] for m in fold_metrics],
        "recall_at_5": [m["recall_at_5"]["value"] for m in fold_metrics],
        "ece": [m["calibration"]["ece"] for m in fold_metrics],
        "brier_score": [m["calibration"]["brier_score"] for m in fold_metrics],
    }
    bucket_metrics = {}
    for bucket in ("head", "mid", "tail"):
        bucket_metrics[bucket] = {}
        for metric in ("auroc", "auprc"):
            bucket_metrics[bucket][metric] = summary([m["buckets"][bucket][metric] for m in fold_metrics])
        bucket_metrics[bucket]["valid_label_counts_by_fold"] = [
            m["buckets"][bucket]["n_valid_labels"] for m in fold_metrics
        ]
    label_names = sorted({name for report in fold_metrics for name in report["per_label"]})
    per_label_summary = {}
    for label in label_names:
        label_rows = [report["per_label"][label] for report in fold_metrics if label in report["per_label"]]
        per_label_summary[label] = {
            "auroc": summary([row.get("auroc") if row.get("valid") else None for row in label_rows]),
            "auprc": summary([row.get("auprc") if row.get("valid") else None for row in label_rows]),
            "n_valid_folds": sum(bool(row.get("valid")) for row in label_rows),
            "support_by_fold": [row["support"] for row in label_rows],
            "bucket_support": label_rows[0].get("bucket_support"),
        }
    return {
        "fold_ids": fold_ids,
        "n_folds": len(fold_metrics),
        "metrics": {name: summary(values) for name, values in paths.items()},
        "bucket_metrics": bucket_metrics,
        "per_label": per_label_summary,
        "valid_label_counts_by_fold": [m["macro"]["n_valid_labels"] for m in fold_metrics],
        "mean_valid_labels_per_fold": float(np.mean([m["macro"]["n_valid_labels"] for m in fold_metrics])),
        "fold_reports": fold_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    metrics = multilabel_metrics(np.load(args.targets), np.load(args.predictions), json.loads(args.labels.read_text()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics["macro"], indent=2))


if __name__ == "__main__":
    main()
