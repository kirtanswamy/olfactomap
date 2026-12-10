"""Classical baselines using the exact same stereo-agnostic canonical SMILES."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.linear_model import LogisticRegression

from smell.data.dataset import load_table
from smell.data.featurize import canonical_smiles
from smell.evaluate import multilabel_metrics

MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fingerprints(smiles: list[str]) -> np.ndarray:
    rows = []
    for value in smiles:
        canonical = canonical_smiles(value)
        mol = Chem.MolFromSmiles(canonical) if canonical else None
        if mol is None:
            raise ValueError(f"Invalid SMILES during common molecular standardisation: {value}")
        rows.append(MORGAN.GetFingerprintAsNumPy(mol).astype(np.float32))
    return np.vstack(rows)


def _per_label_predictions(model_name: str, x_train: np.ndarray, x_test: np.ndarray,
                           y_train: np.ndarray, seed: int) -> np.ndarray:
    probabilities = np.zeros((len(x_test), y_train.shape[1]), dtype=np.float32)
    priors = y_train.mean(axis=0)
    for index in range(y_train.shape[1]):
        target = y_train[:, index]
        if np.unique(target).size < 2 or model_name == "prior":
            probabilities[:, index] = float(priors[index])
            continue
        if model_name == "morgan_lr":
            estimator = LogisticRegression(
                max_iter=2000, C=1.0, class_weight="balanced", solver="liblinear", random_state=seed
            )
        elif model_name == "morgan_lightgbm":
            try:
                from lightgbm import LGBMClassifier
            except ImportError as error:
                raise RuntimeError("Install the optional LightGBM dependency to run this baseline.") from error
            estimator = LGBMClassifier(
                n_estimators=300, learning_rate=0.03, num_leaves=15,
                max_depth=-1, subsample=0.9, colsample_bytree=0.9,
                reg_lambda=1.0, random_state=seed, verbosity=-1, n_jobs=1,
            )
        else:
            raise ValueError(f"Unknown baseline: {model_name}")
        estimator.fit(x_train, target)
        probabilities[:, index] = estimator.predict_proba(x_test)[:, 1]
    return probabilities


def run_baseline(data_dir: Path, split: str, seed: int, fold: int,
                 model_name: str, out_dir: Path) -> dict:
    start = time.perf_counter()
    df, labels = load_table(data_dir)
    fold_col = f"fold_{split}_s{seed}"
    if fold_col not in df:
        raise ValueError(f"Missing split column {fold_col}; rebuild dataset with seed {seed}.")
    fold_values = sorted(df[fold_col].unique().tolist())
    if fold not in fold_values or len(fold_values) < 3:
        raise ValueError(f"Fold {fold} is invalid or split has fewer than three folds.")
    validation_fold = (fold + 1) % len(fold_values)
    values = df[fold_col].to_numpy()
    test_mask = values == fold
    train_mask = (values != fold) & (values != validation_fold)
    if not test_mask.any() or not train_mask.any():
        raise ValueError(f"Fold {fold} in {fold_col} produces an empty training or test partition.")
    train = df.loc[train_mask]
    test = df.loc[test_mask]
    y_train = train[labels].to_numpy(dtype=np.int8)
    y_test = test[labels].to_numpy(dtype=np.int8)
    if model_name == "prior":
        probabilities = np.tile(y_train.mean(axis=0), (len(test), 1)).astype(np.float32)
    else:
        x_train = fingerprints(train["smiles"].tolist())
        x_test = fingerprints(test["smiles"].tolist())
        probabilities = _per_label_predictions(model_name, x_train, x_test, y_train, seed)
    support_reference = df[labels].to_numpy(dtype=np.int64).sum(axis=0)
    metrics = multilabel_metrics(y_test, probabilities, labels, support_reference=support_reference)
    manifest_path = data_dir / "manifest.json"
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest() if manifest_path.exists() else None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    report = {
        "model": model_name, "split": split, "seed": seed, "fold": fold,
        "training_rows": len(train), "test_rows": len(test), "labels": labels,
        "dataset_manifest_sha256": manifest_hash,
        "source_csv_sha256": manifest.get("source_sha256"),
        "configuration": {
            "morgan_radius": 2, "morgan_fp_size": 2048,
            "logistic_regression_C": 1.0 if model_name == "morgan_lr" else None,
            "lightgbm": "300 estimators, learning_rate=0.03, num_leaves=15" if model_name == "morgan_lightgbm" else None,
        },
        "runtime_seconds": time.perf_counter() - start,
        "metrics": metrics,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{model_name}_{split}_f{fold}_s{seed}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("artifacts/dataset"))
    parser.add_argument("--split", choices=["random", "scaffold"], default="random")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--model", choices=["prior", "morgan_lr", "morgan_lightgbm"], default="morgan_lr")
    parser.add_argument("--out", type=Path, default=Path("artifacts/reports/baselines"))
    args = parser.parse_args()
    report = run_baseline(args.data, args.split, args.seed, args.fold, args.model, args.out)
    print(json.dumps(report["metrics"]["macro"], indent=2))


if __name__ == "__main__":
    main()
