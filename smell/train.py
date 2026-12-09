"""Fold training with validation-only selection and calibration; test touched once at end."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch_geometric.loader import DataLoader

from smell.calibrate import PerLabelPlattCalibrator, sha256_file
from smell.data.dataset import load_or_cache_graphs, load_table
from smell.data.featurize import FEATURE_SCHEMA_VERSION, STANDARDISATION_VERSION
from smell.evaluate import multilabel_metrics
from smell.models.mpnn import MPNNOdor


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@torch.no_grad()
def infer(model, loader, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    targets, probabilities, logits = [], [], []
    for batch in loader:
        batch = batch.to(device)
        batch_logits = model(batch)
        logits.append(batch_logits.cpu().numpy())
        probabilities.append(torch.sigmoid(batch_logits).cpu().numpy())
        if hasattr(batch, "y"):
            targets.append(batch.y.cpu().numpy())
    empty_shape = (0, model.n_labels)
    return (
        np.vstack(targets) if targets else np.empty(empty_shape, dtype=np.float32),
        np.vstack(probabilities) if probabilities else np.empty(empty_shape, dtype=np.float32),
        np.vstack(logits) if logits else np.empty(empty_shape, dtype=np.float32),
    )


def model_from_config(n_labels: int, config: dict) -> MPNNOdor:
    values = config["model"]
    return MPNNOdor(
        n_labels=n_labels, hidden=int(values["hidden"]),
        message_steps=int(values["message_steps"]), set2set_steps=int(values["set2set_steps"]),
        dropout=float(values["dropout"]), projection_dim=int(values["projection_dim"]),
        use_global_features=bool(values["use_global_features"]),
    )


def assert_key_disjoint(df, train_idx: np.ndarray, validation_idx: np.ndarray, test_idx: np.ndarray) -> None:
    sets = [set(df.iloc[idx]["inchikey"].astype(str)) for idx in (train_idx, validation_idx, test_idx)]
    for left, right, name in ((0, 1, "train/validation"), (0, 2, "train/test"), (1, 2, "validation/test")):
        overlap = sets[left] & sets[right]
        if overlap:
            raise ValueError(f"InChIKey overlap detected between {name}: {len(overlap)} keys")


def train_fold(
    data_dir: Path, config_path: Path, split: str, fold: int, seed: int,
    epochs_override: int | None = None, device_override: str | None = None,
) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed_everything(seed)
    device = torch.device(device_override or ("cuda" if torch.cuda.is_available() else "cpu"))
    df, labels = load_table(data_dir)
    fold_column = f"fold_{split}_s{seed}"
    if fold_column not in df:
        raise ValueError(f"Missing {fold_column}; rebuild the dataset with split seed {seed}.")
    fold_values = sorted(df[fold_column].unique().tolist())
    n_folds = len(fold_values)
    if set(fold_values) != set(range(n_folds)) or n_folds < 3:
        raise ValueError(f"{fold_column} must contain contiguous folds and at least three folds.")
    if not 0 <= fold < n_folds:
        raise ValueError(f"Fold must be between 0 and {n_folds - 1}.")
    test_fold = fold
    validation_fold = (fold + 1) % n_folds
    if test_fold == validation_fold:
        raise AssertionError("Validation fold must differ from test fold.")
    fold_array = df[fold_column].to_numpy()
    train_idx = np.flatnonzero((fold_array != test_fold) & (fold_array != validation_fold))
    validation_idx = np.flatnonzero(fold_array == validation_fold)
    test_idx = np.flatnonzero(fold_array == test_fold)
    assert_key_disjoint(df, train_idx, validation_idx, test_idx)
    if min(len(train_idx), len(validation_idx), len(test_idx)) == 0:
        raise ValueError("Train, validation and test partitions must all be non-empty.")

    cache_dir = data_dir / "cache"
    graphs = {}
    for name, indices in (("train", train_idx), ("validation", validation_idx), ("test", test_idx)):
        subset = df.iloc[indices].reset_index(drop=True)
        graphs[name] = load_or_cache_graphs(
            subset, labels, cache_dir, f"{split}_{name}_f{fold}_s{seed}",
            preprocessing={"split": split, "fold": fold, "seed": seed, "partition": name},
        )
    train_cfg = config["train"]
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        graphs["train"], batch_size=int(train_cfg["batch_size"]), shuffle=True,
        generator=generator, num_workers=int(train_cfg["num_workers"]),
    )
    val_loader = DataLoader(graphs["validation"], batch_size=256, shuffle=False)
    test_loader = DataLoader(graphs["test"], batch_size=256, shuffle=False)
    model = model_from_config(len(labels), config).to(device)
    train_targets = df.iloc[train_idx][labels].to_numpy(dtype=np.float32)
    positives = train_targets.sum(axis=0)
    negatives = len(train_targets) - positives
    weights = np.clip(negatives / np.maximum(positives, 1), 1.0, float(train_cfg["pos_weight_max"]))
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(train_cfg["lr"]), weight_decay=float(train_cfg["weight_decay"]))
    total_epochs = int(epochs_override if epochs_override is not None else train_cfg["epochs"])
    if total_epochs < 1:
        raise ValueError("epochs must be positive.")
    warmup_epochs = min(int(train_cfg["warmup_epochs"]), total_epochs)
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=max(1, warmup_epochs))
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_epochs - warmup_epochs))
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], milestones=[warmup_epochs])
    best_score = -np.inf
    best_state = None
    best_epoch = 0
    best_validation_metrics = None
    best_selection_metric = "validation_macro_auroc"
    stale_epochs = 0
    patience = int(train_cfg["patience"])

    for epoch in range(total_epochs):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch), batch.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["grad_clip"]))
            optimizer.step()
            total_loss += float(loss.detach()) * batch.num_graphs
        scheduler.step()
        y_val, p_val, logits_val = infer(model, val_loader, device)
        support_reference = df[labels].to_numpy(dtype=np.int64).sum(axis=0)
        val_metrics = multilabel_metrics(y_val, p_val, labels, support_reference=support_reference)
        auroc = val_metrics["macro"]["auroc"]
        if auroc is None:
            raise ValueError(
                "The validation fold has no labels containing both classes; validation macro AUROC "
                "cannot be computed, so this fold cannot be selected without changing the specified criterion."
            )
        score = float(auroc)
        selection_metric = "validation_macro_auroc"
        print(f"epoch={epoch + 1:03d} loss={total_loss / len(graphs['train']):.5f} val_auroc={auroc}")
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            best_validation_metrics = val_metrics
            best_selection_metric = selection_metric
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            break
    if best_state is None:
        raise RuntimeError("Training completed without a valid selected checkpoint.")

    checkpoint_dir = Path(config["paths"]["checkpoint_dir"])
    report_dir = Path(config["paths"]["report_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    run_name = f"{split}_f{fold}_s{seed}"
    checkpoint_path = checkpoint_dir / f"{run_name}.pt"
    torch.save(best_state, checkpoint_path)
    checkpoint_hash = sha256_file(checkpoint_path)
    model.load_state_dict(best_state)
    # Calibration fitting sees validation-fold logits only; test fold remains untouched until below.
    y_val, _, logits_val = infer(model, val_loader, device)
    calibration_path = checkpoint_dir / f"{run_name}.calibration.json"
    calibrator = PerLabelPlattCalibrator().fit(
        logits_val, y_val, labels,
        metadata={
            "checkpoint_sha256": checkpoint_hash, "split": split, "fold": fold, "seed": seed,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "standardisation_version": STANDARDISATION_VERSION,
            "preprocessing_version": STANDARDISATION_VERSION,
            "fitting_source": "validation_fold_logits",
        },
    )
    calibrator.save(calibration_path)
    # Test fold is evaluated only after early stopping and calibration are fixed.
    y_test, raw_test_probabilities, test_logits = infer(model, test_loader, device)
    calibrated_probabilities = calibrator.predict_proba(test_logits, labels)
    support_reference = df[labels].to_numpy(dtype=np.int64).sum(axis=0)
    raw_test_metrics = multilabel_metrics(
        y_test, raw_test_probabilities, labels, support_reference=support_reference
    )
    test_metrics = multilabel_metrics(
        y_test, calibrated_probabilities, labels, support_reference=support_reference
    )
    test_metrics["calibration_comparison"] = {
        "evaluation_source": "untouched_test_fold",
        "raw_sigmoid": {
            "ece": raw_test_metrics["calibration"]["ece"],
            "brier_score": raw_test_metrics["calibration"]["brier_score"],
        },
        "validation_fitted_platt": {
            "ece": test_metrics["calibration"]["ece"],
            "brier_score": test_metrics["calibration"]["brier_score"],
        },
        "ece_method": raw_test_metrics["calibration"]["ece_method"],
        "note": "Both rows are evaluated on the same untouched test fold; the calibrator was fitted only on validation-fold logits.",
    }
    test_metrics["calibration_details"] = {
        "status": "fully_calibrated" if calibrator.calibrated_label_mask().all() else "partially_calibrated_labels",
        "fitting_source": "validation_fold_logits",
        "evaluation_source": "untouched_test_fold",
        "calibrated_label_count": int(calibrator.calibrated_label_mask().sum()),
        "uncalibrated_labels": [label for label, fitted in zip(labels, calibrator.calibrated_label_mask(), strict=True) if not fitted],
    }
    np.save(checkpoint_dir / f"{run_name}_test_logits.npy", test_logits)
    np.save(checkpoint_dir / f"{run_name}_test_targets.npy", y_test)
    np.save(checkpoint_dir / f"{run_name}_test_probabilities_calibrated.npy", calibrated_probabilities)
    manifest_path = data_dir / "manifest.json"
    dataset_manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest() if manifest_path.is_file() else None
    source_csv_sha256 = None
    if manifest_path.is_file():
        dataset_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        source_csv_sha256 = dataset_manifest.get("source_sha256")
    test_metrics["dataset_manifest_sha256"] = dataset_manifest_sha256
    test_metrics["source_csv_sha256"] = source_csv_sha256
    metadata = {
        "repository": "olfactomap", "model_role": "cross_validation_fold_model",
        "run_name": run_name, "split": split,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "source_csv_sha256": source_csv_sha256,
        "fold": fold, "seed": seed, "test_fold": test_fold, "validation_fold": validation_fold,
        "best_epoch": best_epoch, "best_validation_score": float(best_score),
        "selection_metric": best_selection_metric, "labels": labels,
        "model": config["model"], "projection_dim": int(config["model"]["projection_dim"]),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "standardisation_version": STANDARDISATION_VERSION,
        "preprocessing_version": STANDARDISATION_VERSION,
        "checkpoint_sha256": checkpoint_hash,
        "calibration_artifact": calibration_path.name,
        "calibration_sha256": sha256_file(calibration_path),
        "calibration_fitting_source": "validation_fold_logits",
        "validation_metrics": best_validation_metrics,
        "test_metrics_calibrated": test_metrics,
        "row_counts": {"train": len(train_idx), "validation": len(validation_idx), "test": len(test_idx)},
        "class_support_train": {label: int(train_targets[:, i].sum()) for i, label in enumerate(labels)},
    }
    (checkpoint_dir / f"{run_name}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (report_dir / f"{run_name}.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one OlfactoMap CV fold.")
    parser.add_argument("--data", type=Path, default=Path("artifacts/dataset"))
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--split", choices=["random", "scaffold"], default="random")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    args = parser.parse_args()
    result = train_fold(args.data, args.config, args.split, args.fold, args.seed, args.epochs, args.device)
    print(json.dumps({"run_name": result["run_name"], "best_epoch": result["best_epoch"], "checkpoint_sha256": result["checkpoint_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
