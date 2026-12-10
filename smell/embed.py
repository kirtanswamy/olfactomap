"""Fold-specific OOF exports and final-reference-model embedding exports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from smell.calibrate import PerLabelPlattCalibrator, sha256_file
from smell.data.dataset import build_graphs, load_table
from smell.data.featurize import FEATURE_SCHEMA_VERSION, STANDARDISATION_VERSION, mol_to_data
from smell.models.mpnn import MPNNOdor
from smell.train import model_from_config


def _validate_metadata(info: dict, labels: list[str] | None = None) -> None:
    required = [
        "labels", "model", "model_role", "projection_dim", "feature_schema_version",
        "standardisation_version", "preprocessing_version", "dataset_manifest_sha256", "checkpoint_sha256",
    ]
    missing = [key for key in required if key not in info]
    if missing:
        raise ValueError(f"Checkpoint metadata missing compatibility fields: {missing}")
    if labels is not None and info["labels"] != labels:
        raise ValueError("Checkpoint label order is incompatible with dataset.")
    if info["feature_schema_version"] != FEATURE_SCHEMA_VERSION:
        raise ValueError("Checkpoint feature schema version is incompatible.")
    if info.get("preprocessing_version") != STANDARDISATION_VERSION:
        raise ValueError("Checkpoint preprocessing version is incompatible.")
    if info["standardisation_version"] != STANDARDISATION_VERSION:
        raise ValueError("Checkpoint molecular standardisation version is incompatible.")
    if int(info["projection_dim"]) != 256 or int(info["model"].get("projection_dim", -1)) != 256:
        raise ValueError("Checkpoint projection dimension must be exactly 256.")
    if info["model_role"] not in {"cross_validation_fold_model", "final_full_data_reference_model"}:
        raise ValueError(f"Unsupported checkpoint model_role: {info['model_role']!r}")


def load_model(checkpoint: Path, metadata: Path, device: torch.device,
               expected_labels: list[str] | None = None) -> tuple[MPNNOdor, dict]:
    info = json.loads(metadata.read_text(encoding="utf-8"))
    _validate_metadata(info, expected_labels)
    if sha256_file(checkpoint) != info["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint SHA-256 does not match metadata: {checkpoint}")
    model = model_from_config(len(info["labels"]), {"model": info["model"]})
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError("Checkpoint must contain a plain state_dict of tensors.")
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, info


@torch.no_grad()
def encode(model: MPNNOdor, graphs: list, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    embeddings, logits = [], []
    for batch in DataLoader(graphs, batch_size=256, shuffle=False):
        batch = batch.to(device)
        embeddings.append(model.encode(batch).cpu().numpy())
        logits.append(model(batch).cpu().numpy())
    if not embeddings:
        raise ValueError("Cannot encode an empty graph list.")
    return np.vstack(embeddings).astype(np.float32), np.vstack(logits).astype(np.float32)


def assert_oof_checkpoint_assignment(df: pd.DataFrame, fold_column: str, fold: int, seed: int, info: dict) -> np.ndarray:
    """Return only row indices held out by this exact split/fold/seed checkpoint."""
    if (
        info.get("split") != fold_column.removeprefix("fold_").rsplit("_s", 1)[0]
        or int(info.get("fold", -1)) != int(fold)
        or int(info.get("test_fold", fold)) != int(fold)
        or int(info.get("seed", -1)) != int(seed)
    ):
        raise ValueError("Checkpoint identity does not match requested held-out fold.")
    indices = np.flatnonzero(df[fold_column].to_numpy() == fold)
    if not len(indices):
        raise ValueError("Requested held-out fold contains no molecules.")
    return indices



def _export_oof_fold_umap(embeddings: np.ndarray, labels: list[str], fold_id: str, report_dir: Path) -> dict:
    """Create a separate UMAP for one held-out fold; never join fold coordinate systems."""
    report_dir.mkdir(parents=True, exist_ok=True)
    if len(embeddings) < 4:
        return {"status": "Not run", "reason": "At least four held-out molecules are needed for a UMAP plot."}
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import umap
    except ImportError as error:
        raise RuntimeError("Install matplotlib and umap-learn to create fold-specific OOF UMAP reports.") from error
    reducer = umap.UMAP(
        n_components=2, n_neighbors=min(15, len(embeddings) - 1),
        min_dist=0.1, metric="euclidean", random_state=0,
    )
    coordinates = reducer.fit_transform(embeddings)
    figure, axis = plt.subplots(figsize=(8, 6), dpi=160)
    axis.scatter(coordinates[:, 0], coordinates[:, 1], s=8, alpha=0.75)
    axis.set_title(f"OOF embedding visualisation — {fold_id} (fold-specific space)")
    axis.set_xlabel("UMAP 1")
    axis.set_ylabel("UMAP 2")
    axis.text(
        0.01, 0.01,
        "Held-out molecules only · fold-specific coordinates · not comparable across folds",
        transform=axis.transAxes, fontsize=7, alpha=0.8,
    )
    figure.tight_layout()
    output = report_dir / f"umap_oof_{fold_id}.png"
    figure.savefig(output)
    plt.close(figure)
    return {
        "status": "generated", "figure": str(output), "fold_id": fold_id,
        "coordinate_scope": "held-out molecules for one fold checkpoint only; do not combine with other fold spaces",
        "n_molecules": int(len(embeddings)), "projection_dim": int(embeddings.shape[1]),
    }


def export_oof(data_dir: Path, checkpoint_dir: Path, split: str, seed: int, out: Path) -> dict:
    df, labels = load_table(data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold_column = f"fold_{split}_s{seed}"
    if fold_column not in df:
        raise ValueError(f"Dataset does not contain {fold_column}.")
    output_dir = out if out.suffix == "" else out.parent / out.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    all_probabilities = np.full((len(df), len(labels)), np.nan, dtype=np.float32)
    all_logits = np.full_like(all_probabilities, np.nan)
    checkpoint_for_row = np.full(len(df), "", dtype="U128")
    fold_files = []
    fold_umap_reports = []
    calibrated_masks_by_fold = []
    fold_values = sorted(df[fold_column].unique().tolist())
    for fold in fold_values:
        stem = f"{split}_f{fold}_s{seed}"
        checkpoint = checkpoint_dir / f"{stem}.pt"
        metadata = checkpoint_dir / f"{stem}.json"
        model, info = load_model(checkpoint, metadata, device, labels)
        indices = assert_oof_checkpoint_assignment(df, fold_column, int(fold), seed, info)
        # Each row is passed only to the checkpoint whose test fold contains it.
        fold_df = df.iloc[indices].reset_index(drop=True)
        graphs = build_graphs(fold_df, labels)
        embeddings, logits = encode(model, graphs, device)
        calibration_file = checkpoint_dir / f"{stem}.calibration.json"
        if not calibration_file.is_file():
            raise FileNotFoundError(f"Validation-fitted calibrator is required for OOF export: {calibration_file}")
        if info.get("calibration_sha256") != sha256_file(calibration_file):
            raise ValueError(f"OOF calibration artifact hash does not match checkpoint metadata: {calibration_file}")
        calibrator = PerLabelPlattCalibrator.load(
            calibration_file, expected_labels=labels,
            expected_metadata={
                "checkpoint_sha256": info["checkpoint_sha256"], "split": split,
                "fold": int(fold), "seed": seed,
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "standardisation_version": STANDARDISATION_VERSION,
                "preprocessing_version": STANDARDISATION_VERSION,
                "calibration_method": "per_label_platt_logistic_regression",
                "fitting_source": "validation_fold_logits",
            },
        )
        probabilities = calibrator.predict_proba(logits, labels).astype(np.float32)
        calibrated_mask = calibrator.calibrated_label_mask()
        calibrated_masks_by_fold.append(calibrated_mask)
        all_probabilities[indices] = probabilities
        all_logits[indices] = logits
        checkpoint_for_row[indices] = stem
        fold_path = output_dir / f"embeddings_oof_{split}_f{fold}_s{seed}.npz"
        np.savez_compressed(
            fold_path, row_indices=indices, inchikey=df.iloc[indices]["inchikey"].astype(str).to_numpy(dtype="U"),
            smiles=df.iloc[indices]["smiles"].astype(str).to_numpy(dtype="U"),
            embeddings=embeddings, logits=logits, probabilities=probabilities,
            calibrated_label_mask=calibrated_mask,
            checkpoint_id=np.asarray(stem), coordinate_space=np.asarray(f"fold-specific:{stem}"),
            checkpoint_sha256=np.asarray(info["checkpoint_sha256"]),
        )
        fold_files.append(str(fold_path))
        fold_umap_reports.append(_export_oof_fold_umap(
            embeddings=embeddings,
            labels=labels,
            fold_id=f"{split}_f{fold}_s{seed}",
            report_dir=Path("artifacts/reports"),
        ))
    if np.isnan(all_probabilities).any() or np.isnan(all_logits).any() or np.any(checkpoint_for_row == ""):
        raise RuntimeError("OOF export incomplete: at least one row lacks held-out fold predictions.")
    prediction_path = output_dir / f"predictions_oof_{split}_s{seed}.npz"
    np.savez_compressed(
        prediction_path, probabilities=all_probabilities, logits=all_logits,
        calibrated_label_mask_by_fold=np.vstack(calibrated_masks_by_fold),
        checkpoint_for_row=checkpoint_for_row, labels=np.asarray(labels, dtype="U"),
        fold_values=df[fold_column].to_numpy(dtype=np.int16),
    )
    metadata = {
        "export_type": "strict_out_of_fold", "split": split, "seed": seed,
        "n_molecules": len(df), "labels": labels,
        "prediction_file": prediction_path.name,
        "embedding_files": [Path(value).name for value in fold_files],
        "fold_umap_reports": fold_umap_reports,
        "calibrated_label_counts_by_fold": [int(mask.sum()) for mask in calibrated_masks_by_fold],
        "embedding_coordinate_policy": "separate coordinate space per fold checkpoint; never concatenate into a unified UMAP",
        "row_checkpoint_assignments": sorted(set(checkpoint_for_row.tolist())),
        "inference_rule": "each molecule processed only by the model whose test fold contains that molecule",
    }
    (output_dir / f"oof_export_{split}_s{seed}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def export_final_reference(data_dir: Path, checkpoint_dir: Path, out_dir: Path, seed: int = 0,
                           n_neighbors: int = 15, min_dist: float = 0.1) -> dict:
    df, labels = load_table(data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = checkpoint_dir / "reference_model.pt"
    model, info = load_model(checkpoint, checkpoint_dir / "reference_model.json", device, labels)
    if info.get("model_role") != "final_full_data_reference_model":
        raise ValueError("Only the final full-data reference model may create the unified public map.")
    manifest_path = data_dir / "manifest.json"
    manifest_hash = sha256_file(manifest_path) if manifest_path.is_file() else None
    if info.get("dataset_manifest_sha256") != manifest_hash:
        raise ValueError("Reference model was not trained against the current processed dataset manifest.")
    graphs = build_graphs(df.reset_index(drop=True), labels)
    embeddings, _ = encode(model, graphs, device)
    try:
        import umap
    except ImportError as error:
        raise RuntimeError("Install umap-learn to build the final reference map.") from error
    reducer = umap.UMAP(n_components=2, n_neighbors=min(n_neighbors, max(2, len(df) - 1)),
                        min_dist=min_dist, metric="euclidean", random_state=seed)
    coordinates = reducer.fit_transform(embeddings).astype(np.float32)
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    npz_path = output / "reference_map.npz"
    np.savez_compressed(
        npz_path, embeddings=embeddings, coordinates=coordinates,
        smiles=df["smiles"].astype(str).to_numpy(dtype="U"),
        inchikey=df["inchikey"].astype(str).to_numpy(dtype="U"),
    )
    # Joblib/pickle model is generated locally; never load a downloaded/untrusted file.
    import joblib
    reducer_path = output / "reference_umap.joblib"
    joblib.dump(reducer, reducer_path)
    metadata = {
        "model_role": "final_full_data_reference_model",
        "reference_checkpoint_sha256": info["checkpoint_sha256"],
        "feature_schema_version": info["feature_schema_version"],
        "standardisation_version": info["standardisation_version"],
        "projection_dim": 256, "n_molecules": len(df),
        "coordinate_scope": "full-data in-sample visualisation; not an unbiased benchmark",
        "nearest_neighbour_metric": "euclidean in final reference-model 256-D space",
        "umap": {"n_neighbors": n_neighbors, "min_dist": min_dist, "metric": "euclidean", "random_state": seed},
        "map_file": npz_path.name, "umap_model_file": reducer_path.name,
        "umap_model_trust": "trusted-local-only generated artifact",
        "map_sha256": sha256_file(npz_path),
        "umap_model_sha256": sha256_file(reducer_path),
    }
    (output / "reference_map.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    report_dir = Path("artifacts/reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(10, 8), dpi=160)
    axis.scatter(coordinates[:, 0], coordinates[:, 1], s=5, alpha=0.65)
    axis.set_title("OlfactoMap final reference model — full-data visualisation")
    axis.set_xlabel("UMAP 1")
    axis.set_ylabel("UMAP 2")
    axis.text(
        0.01, 0.01, "Final full-data model · in-sample descriptive map · not an unbiased benchmark",
        transform=axis.transAxes, fontsize=7, alpha=0.8,
    )
    figure.tight_layout()
    figure.savefig(report_dir / "umap_reference_full_data.png")
    plt.close(figure)
    return metadata


def export_external_reference(csv_path: Path, smiles_col: str, checkpoint_dir: Path,
                              map_dir: Path, out: Path) -> dict:
    frame = pd.read_csv(csv_path)
    if smiles_col not in frame:
        raise ValueError(f"SMILES column {smiles_col!r} not found in {csv_path}.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, info = load_model(checkpoint_dir / "reference_model.pt", checkpoint_dir / "reference_model.json", device)
    if info.get("model_role") != "final_full_data_reference_model":
        raise ValueError("External reference coordinates require the final full-data reference model.")
    training_keys_path = Path("artifacts/dataset/inchikeys.json")
    if not training_keys_path.is_file():
        raise FileNotFoundError("Training-set InChIKey index is required for external-molecule export.")
    training_keys = set(json.loads(training_keys_path.read_text(encoding="utf-8")))
    graphs = []
    canonical = []
    for value in frame[smiles_col].astype(str):
        graph = mol_to_data(value)
        if graph is None:
            raise ValueError(f"Invalid external SMILES: {value}")
        from smell.data.featurize import inchi_key
        key = inchi_key(graph.smiles)
        if key in training_keys:
            raise ValueError("External export input includes a molecule already in the training dataset.")
        graphs.append(graph)
        canonical.append(graph.smiles)
    embeddings, _ = encode(model, graphs, device)
    map_info = json.loads((map_dir / "reference_map.json").read_text(encoding="utf-8"))
    if map_info.get("model_role") != "final_full_data_reference_model":
        raise ValueError("Reference map does not identify the final full-data model.")
    if map_info.get("feature_schema_version") != info.get("feature_schema_version") or map_info.get("standardisation_version") != info.get("standardisation_version"):
        raise ValueError("Reference map feature/standardisation schema is incompatible with the reference checkpoint.")
    if int(map_info.get("projection_dim", -1)) != int(info.get("projection_dim", -2)):
        raise ValueError("Reference map projection dimension is incompatible with the reference checkpoint.")
    if map_info["reference_checkpoint_sha256"] != info["checkpoint_sha256"]:
        raise ValueError("Reference map and requested checkpoint identities differ.")
    if map_info.get("map_file") != "reference_map.npz" or map_info.get("umap_model_file") != "reference_umap.joblib":
        raise ValueError("Reference map metadata contains unexpected artifact filenames.")
    if sha256_file(map_dir / map_info["map_file"]) != map_info.get("map_sha256"):
        raise ValueError("Reference map index hash does not match its metadata.")
    if sha256_file(map_dir / map_info["umap_model_file"]) != map_info.get("umap_model_sha256"):
        raise ValueError("Reference UMAP model hash does not match its metadata.")
    import joblib
    reducer = joblib.load(map_dir / map_info["umap_model_file"])
    coordinates = reducer.transform(embeddings).astype(np.float32)
    with np.load(map_dir / map_info["map_file"], allow_pickle=False) as index:
        reference_embeddings = index["embeddings"]
        reference_coords = index["coordinates"]
        reference_smiles = index["smiles"]
        reference_keys = index["inchikey"]
    distances = np.linalg.norm(embeddings[:, None, :] - reference_embeddings[None, :, :], axis=2)
    k = min(5, len(reference_embeddings))
    nearest = np.argsort(distances, axis=1)[:, :k]
    output = Path(out)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output, embeddings=embeddings, coordinates=coordinates,
        canonical_smiles=np.asarray(canonical, dtype="U"),
        neighbour_indices=nearest, neighbour_distances=np.take_along_axis(distances, nearest, axis=1),
        neighbour_smiles=reference_smiles[nearest], neighbour_coordinates=reference_coords[nearest],
        neighbour_inchikey=reference_keys[nearest],
    )
    return {"output": str(output), "n_molecules": len(graphs), "reference_checkpoint_sha256": info["checkpoint_sha256"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="OlfactoMap embedding export.")
    sub = parser.add_subparsers(dest="mode", required=True)
    oof = sub.add_parser("oof")
    oof.add_argument("--data", type=Path, default=Path("artifacts/dataset"))
    oof.add_argument("--checkpoints", type=Path, default=Path("artifacts/checkpoints"))
    oof.add_argument("--split", choices=["random", "scaffold"], default="random")
    oof.add_argument("--seed", type=int, default=0)
    oof.add_argument("--out", type=Path, default=Path("artifacts/embeddings"))
    final = sub.add_parser("final-reference")
    final.add_argument("--data", type=Path, default=Path("artifacts/dataset"))
    final.add_argument("--checkpoints", type=Path, default=Path("artifacts/checkpoints"))
    final.add_argument("--out", type=Path, default=Path("artifacts/embeddings"))
    final.add_argument("--seed", type=int, default=0)
    final.add_argument("--n-neighbors", type=int, default=15)
    final.add_argument("--min-dist", type=float, default=0.1)
    external = sub.add_parser("external-reference")
    external.add_argument("--csv", type=Path, required=True)
    external.add_argument("--smiles-col", default="smiles")
    external.add_argument("--checkpoints", type=Path, default=Path("artifacts/checkpoints"))
    external.add_argument("--map-dir", type=Path, default=Path("artifacts/embeddings"))
    external.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "oof":
        result = export_oof(args.data, args.checkpoints, args.split, args.seed, args.out)
    elif args.mode == "final-reference":
        result = export_final_reference(args.data, args.checkpoints, args.out, args.seed, args.n_neighbors, args.min_dist)
    else:
        result = export_external_reference(args.csv, args.smiles_col, args.checkpoints, args.map_dir, args.out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
