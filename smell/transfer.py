"""Optional Dravnieks (1985) and Keller (2016) transfer-task evaluation hooks.

The external task datasets are intentionally not bundled. Supply a prepared CSV
with an explicit SMILES column and a single binary or numeric target column.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from smell.data.featurize import canonical_smiles, mol_to_data
from smell.embed import encode, load_model
from smell.models.baselines import fingerprints

TASKS = {"dravnieks_1985": "Dravnieks (1985) odor descriptor transfer task",
         "keller_2016": "Keller (2016) olfactory perceptual transfer task"}


def run_transfer_task(task: str, csv_path: Path | None, target_col: str | None,
                      smiles_col: str = "smiles", task_type: str = "classification",
                      checkpoint_dir: Path = Path("artifacts/checkpoints"), split: str = "random",
                      seed: int = 0, out_dir: Path = Path("artifacts/reports/transfer")) -> dict:
    if task not in TASKS:
        raise ValueError(f"Unknown transfer task {task}; choose from {sorted(TASKS)}")
    if csv_path is None:
        result = {"task": task, "description": TASKS[task], "status": "Not run",
                  "reason": "External transfer dataset has not been supplied; no dataset is bundled."}
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{task}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    if not target_col:
        raise ValueError("--target-col is required when a transfer CSV is supplied.")
    frame = pd.read_csv(csv_path)
    if smiles_col not in frame or target_col not in frame:
        raise ValueError(f"Transfer CSV must contain columns {smiles_col!r} and {target_col!r}.")
    clean_smiles, clean_targets = [], []
    for smiles, target in zip(frame[smiles_col], frame[target_col], strict=True):
        canonical = canonical_smiles(str(smiles))
        value = pd.to_numeric(pd.Series([target]), errors="coerce").iloc[0]
        if canonical is not None and pd.notna(value):
            clean_smiles.append(canonical)
            clean_targets.append(float(value))
    y = np.asarray(clean_targets, dtype=np.float64)
    if len(y) < 10:
        raise ValueError("At least ten valid labelled molecules are required for a transfer evaluation.")
    if task_type == "classification" and not np.isin(y, [0, 1]).all():
        raise ValueError("Classification transfer targets must be binary 0/1 values.")
    indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.2, random_state=seed,
        stratify=y if task_type == "classification" else None,
    )
    target_hash = hashlib.sha256(np.asarray(y, dtype=np.float64).tobytes()).hexdigest()
    x_morgan = fingerprints(clean_smiles)
    device = __import__("torch").device("cuda" if __import__("torch").cuda.is_available() else "cpu")
    fold_reports = []
    for fold in range(5):
        checkpoint = checkpoint_dir / f"{split}_f{fold}_s{seed}.pt"
        model, info = load_model(checkpoint, checkpoint.with_suffix(".json"), device)
        graphs = [mol_to_data(value) for value in clean_smiles]
        if any(graph is None for graph in graphs):
            raise ValueError("A transfer SMILES could not be featurised after canonicalisation.")
        embedding, _ = encode(model, graphs, device)
        features = {
            "pom_embedding": embedding,
            "morgan_fingerprint": x_morgan,
        }
        method_reports = {}
        for method, matrix in features.items():
            if task_type == "classification":
                estimator = LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear", random_state=seed)
                estimator.fit(matrix[train_idx], y[train_idx].astype(int))
                predictions = estimator.predict_proba(matrix[test_idx])[:, 1]
                metrics = {"auroc": float(roc_auc_score(y[test_idx], predictions)) if np.unique(y[test_idx]).size == 2 else None,
                           "auprc": float(average_precision_score(y[test_idx], predictions)) if np.unique(y[test_idx]).size == 2 else None,
                           "accuracy_at_0_5": float(accuracy_score(y[test_idx], predictions >= 0.5))}
            else:
                estimator = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))
                estimator.fit(matrix[train_idx], y[train_idx])
                predictions = estimator.predict(matrix[test_idx])
                metrics = {"r2": float(r2_score(y[test_idx], predictions)),
                           "mae": float(mean_absolute_error(y[test_idx], predictions))}
            method_reports[method] = metrics
        fold_reports.append({"fold": fold, "checkpoint_sha256": info["checkpoint_sha256"], "metrics": method_reports})
    def aggregate(method: str, metric: str) -> dict:
        values = [row["metrics"][method][metric] for row in fold_reports]
        values = [value for value in values if value is not None and np.isfinite(value)]
        return {"mean": float(np.mean(values)) if values else None,
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else (0.0 if values else None),
                "n_valid_folds": len(values)}
    metric_names = ["auroc", "auprc", "accuracy_at_0_5"] if task_type == "classification" else ["r2", "mae"]
    manifest_path = Path("artifacts/dataset/manifest.json")
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest() if manifest_path.exists() else None
    result = {
        "task": task, "description": TASKS[task], "status": "evaluated",
        "external_dataset": str(csv_path), "external_dataset_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "external_dataset_target_sha256": target_hash, "valid_rows": len(y),
        "smiles_column": smiles_col, "target_column": target_col, "task_type": task_type,
        "train_rows": len(train_idx), "test_rows": len(test_idx), "split_seed": seed,
        "pom_embeddings_policy": "each CV fold model evaluated independently in its own coordinate space; vectors are never averaged",
        "dataset_manifest_sha256": manifest_hash,
        "aggregate": {method: {metric: aggregate(method, metric) for metric in metric_names}
                      for method in ["pom_embedding", "morgan_fingerprint"]},
        "fold_results": fold_reports,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{task}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=sorted(TASKS), required=True)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--smiles-col", default="smiles")
    parser.add_argument("--target-col")
    parser.add_argument("--task-type", choices=["classification", "regression"], default="classification")
    parser.add_argument("--checkpoints", type=Path, default=Path("artifacts/checkpoints"))
    parser.add_argument("--split", choices=["random", "scaffold"], default="random")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("artifacts/reports/transfer"))
    args = parser.parse_args()
    print(json.dumps(run_transfer_task(args.task, args.csv, args.target_col, args.smiles_col,
                                       args.task_type, args.checkpoints, args.split, args.seed, args.out), indent=2))


if __name__ == "__main__":
    main()
