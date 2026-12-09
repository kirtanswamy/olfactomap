"""Train the single full-data reference model used for the public OlfactoMap."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch_geometric.loader import DataLoader

from smell.calibrate import sha256_file
from smell.data.dataset import load_or_cache_graphs, load_table
from smell.data.featurize import FEATURE_SCHEMA_VERSION, STANDARDISATION_VERSION
from smell.train import model_from_config, seed_everything


def _assert_cv_complete(
    checkpoint_dir: Path, data_dir: Path, config: dict, labels: list[str],
) -> dict:
    """Require every configured CV split/fold/seed checkpoint before production reference fitting."""
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Dataset manifest is required before final reference training.")
    manifest_hash = sha256_file(manifest_path)
    checked = []
    for split in ("random", "scaffold"):
        for seed in (0, 1):
            for fold in range(5):
                stem = f"{split}_f{fold}_s{seed}"
                checkpoint = checkpoint_dir / f"{stem}.pt"
                metadata_path = checkpoint_dir / f"{stem}.json"
                calibration_path = checkpoint_dir / f"{stem}.calibration.json"
                if not checkpoint.is_file() or not metadata_path.is_file() or not calibration_path.is_file():
                    raise FileNotFoundError(
                        f"CV is incomplete: missing checkpoint, metadata or calibration artifact for {stem}."
                    )
                info = json.loads(metadata_path.read_text(encoding="utf-8"))
                if info.get("model_role") != "cross_validation_fold_model":
                    raise ValueError(f"Unexpected model role for CV checkpoint {stem}.")
                if info.get("labels") != labels or info.get("model") != config["model"]:
                    raise ValueError(f"CV checkpoint {stem} has incompatible labels or model configuration.")
                if (
                    info.get("feature_schema_version") != FEATURE_SCHEMA_VERSION
                    or info.get("standardisation_version") != STANDARDISATION_VERSION
                    or info.get("preprocessing_version") != STANDARDISATION_VERSION
                    or int(info.get("projection_dim", -1)) != int(config["model"].get("projection_dim", -2))
                    or int(info.get("projection_dim", -1)) != 256
                ):
                    raise ValueError(f"CV checkpoint {stem} has incompatible feature/preprocessing/projection metadata.")
                if info.get("dataset_manifest_sha256") != manifest_hash:
                    raise ValueError(f"CV checkpoint {stem} was trained on a different dataset manifest.")
                if info.get("checkpoint_sha256") != sha256_file(checkpoint):
                    raise ValueError(f"CV checkpoint hash mismatch for {stem}.")
                if info.get("calibration_sha256") != sha256_file(calibration_path):
                    raise ValueError(f"CV calibration hash mismatch for {stem}.")
                if info.get("calibration_fitting_source") != "validation_fold_logits":
                    raise ValueError(f"CV checkpoint {stem} lacks validation-only calibration evidence.")
                if info.get("test_metrics_calibrated") is None or int(info.get("best_epoch", 0)) < 1:
                    raise ValueError(f"CV checkpoint {stem} has no completed held-out test evaluation.")
                if (
                    info.get("split") != split
                    or int(info.get("fold", -1)) != fold
                    or int(info.get("seed", -1)) != seed
                    or int(info.get("test_fold", -1)) != fold
                    or int(info.get("validation_fold", -1)) != (fold + 1) % 5
                ):
                    raise ValueError(f"CV checkpoint {stem} has invalid split/seed/train/validation/test identity.")
                checked.append(stem)
    return {"dataset_manifest_sha256": manifest_hash, "cv_checkpoints_verified": checked}

def train_reference(
    data_dir: Path, config_path: Path, epochs: int, seed: int = 0,
    device_name: str = "cpu", require_complete_cv: bool = True,
) -> dict:
    """Fit the final representation on all curated rows after CV hyperparameters are fixed.

    Epoch count must be selected from completed CV runs (for example, median best_epoch).
    This full-data model is for visualisation and production inference, never unbiased scoring.
    """
    if epochs < 1:
        raise ValueError("A positive fixed epoch count selected from CV is required.")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed_everything(seed)
    device = torch.device(device_name)
    df, labels = load_table(data_dir)
    cv_evidence = _assert_cv_complete(Path(config["paths"]["checkpoint_dir"]), data_dir, config, labels) if require_complete_cv else {
        "status": "smoke_only_incomplete_cv_allowed", "reason": "Explicit smoke-fixture mode; never use this flag for production reference artifacts."
    }
    graphs = load_or_cache_graphs(df.reset_index(drop=True), labels, data_dir / "cache", f"reference_s{seed}")
    loader = DataLoader(graphs, batch_size=int(config["train"]["batch_size"]), shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    model = model_from_config(len(labels), config).to(device)
    targets = df[labels].to_numpy(dtype=np.float32)
    positives = targets.sum(axis=0)
    weights = np.clip((len(targets) - positives) / np.maximum(positives, 1), 1.0,
                      float(config["train"]["pos_weight_max"]))
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config["train"]["lr"]),
        weight_decay=float(config["train"]["weight_decay"]),
    )
    warmup_epochs = min(int(config["train"]["warmup_epochs"]), epochs)
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=max(1, warmup_epochs),
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs - warmup_epochs),
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs],
    )
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch), batch.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["train"]["grad_clip"]))
            optimizer.step()
            total += float(loss.detach()) * batch.num_graphs
        scheduler.step()
        print(f"reference_epoch={epoch + 1:03d} loss={total / len(graphs):.5f}")
    output = Path(config["paths"]["checkpoint_dir"])
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "reference_model.pt"
    torch.save(model.state_dict(), checkpoint)
    manifest_path = data_dir / "manifest.json"
    dataset_manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest() if manifest_path.is_file() else None
    metadata = {
        "repository": "olfactomap", "model_role": "final_full_data_reference_model",
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "cv_completion_evidence": cv_evidence,
        "training_rows": len(df), "epochs": epochs, "seed": seed, "labels": labels,
        "model": config["model"], "projection_dim": config["model"]["projection_dim"],
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "standardisation_version": STANDARDISATION_VERSION,
        "preprocessing_version": STANDARDISATION_VERSION,
        "checkpoint_sha256": sha256_file(checkpoint),
        "visualisation_scope": "full-data in-sample; not an unbiased benchmark",
        "epoch_selection_note": "Set after CV hyperparameters and epoch selection are complete.",
    }
    (output / "reference_model.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("artifacts/dataset"))
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--allow-incomplete-cv-smoke-only", action="store_true",
        help="Explicitly bypass the CV completion guard for temporary synthetic smoke fixtures only.",
    )
    args = parser.parse_args()
    print(json.dumps(train_reference(
        args.data, args.config, args.epochs, args.seed, args.device,
        require_complete_cv=not args.allow_incomplete_cv_smoke_only,
    ), indent=2))


if __name__ == "__main__":
    main()
