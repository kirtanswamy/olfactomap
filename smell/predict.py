"""Single-checkpoint and calibrated probability-ensemble inference."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

from smell.calibrate import PerLabelPlattCalibrator, sha256_file
from smell.data.featurize import FEATURE_SCHEMA_VERSION, STANDARDISATION_VERSION, inchi_key, mol_to_data
from smell.embed import load_model
from smell.models.mpnn import MPNNOdor

MAX_TOP_K = 50


def validate_ensemble_metadata(infos: list[dict]) -> None:
    """Reject ensemble members with incompatible schemas or representation configs."""
    if not infos:
        raise ValueError("At least one checkpoint metadata object is required.")
    base = infos[0]
    compatibility_fields = [
        "labels", "split", "feature_schema_version", "standardisation_version",
        "preprocessing_version", "projection_dim", "model", "dataset_manifest_sha256",
    ]
    for position, info in enumerate(infos[1:], start=1):
        for field in compatibility_fields:
            if info.get(field) != base.get(field):
                raise ValueError(f"Ensemble checkpoint {position} incompatibility for {field}.")


def resolve_device(device_override: str | None = None) -> torch.device:
    requested = (device_override or os.getenv("SMELL_DEVICE") or "").strip().lower()
    if requested:
        return torch.device(requested)
    has_cuda = torch.cuda.is_available() and torch.cuda.device_count() > 0
    return torch.device("cuda" if has_cuda else "cpu")


class OdorPredictor:
    """Inference from one checkpoint; uncalibrated probabilities are labelled honestly."""

    def __init__(
        self,
        checkpoint: str | Path,
        metadata: str | Path | None = None,
        calibration: str | Path | None = None,
    ) -> None:
        self.checkpoint = Path(checkpoint)
        self.metadata_path = Path(metadata) if metadata else self.checkpoint.with_suffix(".json")
        self.device = resolve_device()
        self.model, self.info = load_model(self.checkpoint, self.metadata_path, self.device)
        if self.info.get("model_role") != "final_full_data_reference_model":
            raise ValueError(
                "Single-model inference is reserved for the final reference model. CV checkpoints are used only for strict OOF/transfer evaluation or compatible external probability ensembles."
            )
        self.labels = self.info["labels"]
        if calibration:
            raise ValueError(
                "The full-data reference model has no validation-fitted calibration artifact. "
                "Its sigmoid outputs are reported as uncalibrated; use the calibrated CV ensemble for unseen external molecules."
            )

    @torch.no_grad()
    def predict_logits(self, smiles: str) -> tuple[str, np.ndarray, np.ndarray]:
        graph = mol_to_data(smiles)
        if graph is None:
            raise ValueError("The supplied SMILES could not be parsed by RDKit.")
        batch = Batch.from_data_list([graph]).to(self.device)
        logits = self.model(batch).cpu().numpy()[0]
        embedding = self.model.encode(batch).cpu().numpy()[0]
        return graph.smiles, logits, embedding

    def predict(self, smiles: str, top_k: int = 10) -> dict:
        if not 1 <= top_k <= min(MAX_TOP_K, len(self.labels)):
            raise ValueError(f"top_k must be between 1 and {min(MAX_TOP_K, len(self.labels))}.")
        canonical, logits, embedding = self.predict_logits(smiles)
        probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))
        calibrated = False
        order = np.argsort(-probabilities)[:top_k]
        return {
            "canonical_smiles": canonical,
            "calibration": {"applied": calibrated, "status": "calibrated" if calibrated else "uncalibrated_sigmoid"},
            "artifact_versions": {
                "feature_schema_version": self.info["feature_schema_version"],
                "standardisation_version": self.info["standardisation_version"],
                "projection_dim": self.info["projection_dim"],
                "model_role": self.info["model_role"],
            },
            "prediction_scope": "final full-data reference model; predictions on curated training molecules are in-sample and are not unbiased performance evidence",
            "predictions": [
                {"descriptor": self.labels[index], "probability": float(probabilities[index]), "calibrated": False}
                for index in order
            ],
            "embedding": embedding.astype(float).tolist(),
            "map": {
                "status": "unavailable",
                "position": None,
                "nearest_neighbours": [],
                "message": "The single-reference predictor does not have a verified map index loaded.",
            },
        }


class OdorEnsemblePredictor:
    """Ensemble probabilities across compatible CV models; embeddings use final reference only."""

    def __init__(
        self,
        checkpoints: list[Path],
        reference_checkpoint: Path | None = None,
        map_dir: Path | None = None,
        training_keys_path: Path | None = None,
    ) -> None:
        if not checkpoints:
            raise FileNotFoundError("No ensemble checkpoints were provided.")
        if training_keys_path is None or not training_keys_path.is_file():
            raise FileNotFoundError(
                "A processed-dataset InChIKey index is required to ensure CV ensembles only predict unseen molecules."
            )
        loaded_keys = json.loads(training_keys_path.read_text(encoding="utf-8"))
        if not isinstance(loaded_keys, list) or not all(isinstance(item, str) and item for item in loaded_keys):
            raise ValueError("Training InChIKey index must be a JSON list of non-empty strings.")
        self.training_keys = set(loaded_keys)
        self.device = resolve_device()
        self.models: list[MPNNOdor] = []
        self.infos: list[dict] = []
        self.calibrators: list[PerLabelPlattCalibrator | None] = []
        for checkpoint in checkpoints:
            metadata_path = checkpoint.with_suffix(".json")
            model, info = load_model(checkpoint, metadata_path, self.device)
            calibration_path = checkpoint.parent / f"{checkpoint.stem}.calibration.json"
            if not calibration_path.is_file():
                raise FileNotFoundError(f"Validation-fitted calibration artifact is missing: {calibration_path}")
            if info.get("calibration_sha256") != sha256_file(calibration_path):
                raise ValueError(f"Calibration artifact SHA-256 does not match checkpoint metadata: {calibration_path}")
            calibrator = PerLabelPlattCalibrator.load(
                calibration_path, expected_labels=info["labels"],
                expected_metadata={
                    "checkpoint_sha256": info["checkpoint_sha256"],
                    "split": info["split"], "fold": int(info["fold"]), "seed": int(info["seed"]),
                    "feature_schema_version": FEATURE_SCHEMA_VERSION,
                    "standardisation_version": STANDARDISATION_VERSION,
                    "preprocessing_version": STANDARDISATION_VERSION,
                    "calibration_method": "per_label_platt_logistic_regression",
                },
            )
            self.models.append(model)
            self.infos.append(info)
            self.calibrators.append(calibrator)
        validate_ensemble_metadata(self.infos)
        base = self.infos[0]
        identities = {(int(info.get("fold", -1)), int(info.get("seed", -1))) for info in self.infos}
        required_identities = {(fold, seed) for fold in range(5) for seed in (0, 1)}
        if len(self.infos) != 10 or identities != required_identities:
            raise ValueError(
                "External probability ensemble requires exactly one checkpoint for each of five folds and seeds 0 and 1."
            )
        if any(info.get("model_role") != "cross_validation_fold_model" for info in self.infos):
            raise ValueError("Only explicitly identified CV fold checkpoints may enter the external probability ensemble.")
        if any(cal is None for cal in self.calibrators) and not all(cal is None for cal in self.calibrators):
            raise ValueError("Cannot ensemble a mixture of calibrated and uncalibrated checkpoints.")
        self.labels = base["labels"]
        self.reference_predictor = None
        self.map_data = None
        self.reducer = None
        self.map_status = "unavailable"
        self.map_error: str | None = None
        if reference_checkpoint and reference_checkpoint.is_file():
            reference_meta = reference_checkpoint.with_suffix(".json")
            ref_model, ref_info = load_model(reference_checkpoint, reference_meta, self.device, self.labels)
            if ref_info.get("model_role") != "final_full_data_reference_model":
                raise ValueError("Reference checkpoint does not identify as the final full-data model.")
            for field in ("labels", "feature_schema_version", "standardisation_version", "preprocessing_version", "projection_dim", "model"):
                if ref_info.get(field) != base.get(field):
                    raise ValueError(f"Reference checkpoint is incompatible with CV ensemble for {field}.")
            self.reference_predictor = (ref_model, ref_info)
            if map_dir:
                self._load_reference_map(map_dir, ref_info)

    def _load_reference_map(self, map_dir: Path, ref_info: dict) -> None:
        """Load only checksum-verified local map artifacts; degrade map readiness independently."""
        self.map_data = None
        self.reducer = None
        self.map_status = "unavailable"
        try:
            metadata_path = map_dir / "reference_map.json"
            if not metadata_path.is_file():
                self.map_error = "Reference map metadata is missing."
                return
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("model_role") != "final_full_data_reference_model":
                raise ValueError("Reference map metadata has an incompatible model role.")
            if metadata.get("reference_checkpoint_sha256") != ref_info.get("checkpoint_sha256"):
                raise ValueError("Reference map was generated by a different reference checkpoint.")
            for field in ("feature_schema_version", "standardisation_version"):
                if metadata.get(field) != ref_info.get(field):
                    raise ValueError(f"Reference map metadata is incompatible for {field}.")
            if int(metadata.get("projection_dim", -1)) != int(ref_info.get("projection_dim", -2)):
                raise ValueError("Reference map projection dimension is incompatible with its checkpoint.")
            map_filename = metadata.get("map_file")
            reducer_filename = metadata.get("umap_model_file")
            if map_filename != "reference_map.npz" or reducer_filename != "reference_umap.joblib":
                raise ValueError("Reference map metadata contains unexpected artifact filenames.")
            map_path = map_dir / map_filename
            reducer_path = map_dir / reducer_filename
            if not map_path.is_file() or not reducer_path.is_file():
                self.map_error = "Reference map index or UMAP transform artifact is missing."
                return
            if sha256_file(map_path) != metadata.get("map_sha256"):
                raise ValueError("Reference map index SHA-256 does not match metadata.")
            if sha256_file(reducer_path) != metadata.get("umap_model_sha256"):
                raise ValueError("Reference UMAP model SHA-256 does not match metadata.")
            with np.load(map_path, allow_pickle=False) as data:
                map_data = {key: data[key].copy() for key in data.files}
            required_arrays = {"embeddings", "coordinates", "smiles", "inchikey"}
            if not required_arrays.issubset(map_data):
                raise ValueError("Reference map index is missing required arrays.")
            embeddings = map_data["embeddings"]
            coordinates = map_data["coordinates"]
            row_count = embeddings.shape[0] if embeddings.ndim == 2 else -1
            if embeddings.ndim != 2 or embeddings.shape[1] != int(ref_info["projection_dim"]):
                raise ValueError("Reference map embedding dimension is incompatible with the model.")
            if coordinates.shape != (row_count, 2) or any(len(map_data[name]) != row_count for name in ("smiles", "inchikey")):
                raise ValueError("Reference map arrays have inconsistent row counts or coordinate dimensions.")
            if not np.isfinite(embeddings).all() or not np.isfinite(coordinates).all():
                raise ValueError("Reference map contains non-finite values.")
            # The reducer is joblib/pickle and is loaded only after its generated-local checksum matches.
            import joblib
            reducer = joblib.load(reducer_path)
            self.map_data = map_data
            self.reducer = reducer
            self.map_status = "ready"
            self.map_error = None
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError, ImportError) as error:
            self.map_data = None
            self.reducer = None
            self.map_status = "unavailable"
            self.map_error = str(error)

    @torch.no_grad()
    def predict(self, smiles: str, top_k: int = 10) -> dict:
        if not 1 <= top_k <= min(MAX_TOP_K, len(self.labels)):
            raise ValueError(f"top_k must be between 1 and {min(MAX_TOP_K, len(self.labels))}.")
        graph = mol_to_data(smiles)
        if graph is None:
            raise ValueError("The supplied SMILES could not be parsed by RDKit.")
        batch = Batch.from_data_list([graph]).to(self.device)
        key = inchi_key(graph.smiles)
        if key is None:
            raise ValueError("Could not calculate the standardised InChIKey for this molecule.")
        if key in self.training_keys:
            raise ValueError(
                "This molecule is present in the curated training dataset. Use its strict out-of-fold prediction export; CV ensemble inference is restricted to unseen external molecules."
            )
        probabilities_by_model = []
        raw_probabilities_by_model = []
        calibration_masks = []
        for model, calibrator in zip(self.models, self.calibrators, strict=True):
            logits = model(batch).cpu().numpy()
            raw_probabilities_by_model.append(1.0 / (1.0 + np.exp(-np.clip(logits[0], -40, 40))))
            probabilities_by_model.append(calibrator.predict_proba(logits, self.labels)[0])
            calibration_masks.append(calibrator.calibrated_label_mask())
        raw_ensemble = np.mean(np.vstack(raw_probabilities_by_model), axis=0)
        calibrated_ensemble = np.mean(np.vstack(probabilities_by_model), axis=0)
        # Use calibrated probabilities only where every ensemble member has a valid per-label fit.
        calibrated_mask = np.all(np.vstack(calibration_masks), axis=0)
        probabilities = np.where(calibrated_mask, calibrated_ensemble, raw_ensemble)
        fully_calibrated = bool(calibrated_mask.all())
        any_calibrated = bool(calibrated_mask.any())
        calibration_status = (
            "calibrated_ensemble" if fully_calibrated
            else "partially_calibrated_labels" if any_calibrated
            else "uncalibrated_sigmoid_ensemble"
        )
        result = {
            "canonical_smiles": graph.smiles,
            "calibration": {
                "applied": any_calibrated,
                "status": calibration_status,
                "calibrated_label_count": int(calibrated_mask.sum()),
                "uncalibrated_labels": [label for label, fitted in zip(self.labels, calibrated_mask, strict=True) if not fitted],
                "method": "per-label Platt scaling on validation-fold logits; sigmoid fallback for labels without two validation classes",
            },
            "artifact_versions": {
                "feature_schema_version": self.infos[0]["feature_schema_version"],
                "standardisation_version": self.infos[0]["standardisation_version"],
                "projection_dim": self.infos[0]["projection_dim"],
                "ensemble_checkpoints": len(self.models),
                "prediction_ensemble": "mean of per-checkpoint probabilities; no embedding averaging",
            },
            "predictions": [
                {"descriptor": self.labels[index], "probability": float(probabilities[index]),
                 "calibrated": bool(calibrated_mask[index])}
                for index in np.argsort(-probabilities)[:top_k]
            ],
            "map": {"status": "unavailable", "position": None, "nearest_neighbours": [],
                    "message": self.map_error or "Final reference map artifacts are not available."},
        }
        if self.reference_predictor is not None:
            ref_model, ref_info = self.reference_predictor
            embedding = ref_model.encode(batch).cpu().numpy()[0]
            result["embedding"] = embedding.astype(float).tolist()
            if self.map_data is not None and self.reducer is not None:
                position = self.reducer.transform(embedding.reshape(1, -1))[0]
                distances = np.linalg.norm(self.map_data["embeddings"] - embedding[None, :], axis=1)
                if key:
                    distances[self.map_data["inchikey"] == key] = np.inf
                order = np.argsort(distances)[:min(5, len(distances))]
                result["map"] = {
                    "status": "ready", "position": {"x": float(position[0]), "y": float(position[1])},
                    "coordinate_scope": "final full-data reference model; descriptive visualisation only",
                    "nearest_neighbours": [
                        {"smiles": str(self.map_data["smiles"][i]), "inchikey": str(self.map_data["inchikey"][i]),
                         "distance": float(distances[i]), "x": float(self.map_data["coordinates"][i, 0]),
                         "y": float(self.map_data["coordinates"][i, 1])}
                        for i in order if np.isfinite(distances[i])
                    ],
                }
        return result


def checkpoints_from_pattern(checkpoint_dir: Path, pattern: str) -> list[Path]:
    paths = sorted(checkpoint_dir.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No checkpoints matched {pattern!r} in {checkpoint_dir}.")
    # Validate all checkpoint file/metadata pairs before any prediction averaging.
    for path in paths:
        if not path.with_suffix(".json").is_file():
            raise FileNotFoundError(f"Checkpoint metadata is missing for {path}.")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smiles", required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("artifacts/checkpoints"))
    parser.add_argument("--ensemble-pattern")
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("artifacts/checkpoints/reference_model.pt"))
    parser.add_argument("--map-dir", type=Path, default=Path("artifacts/embeddings"))
    parser.add_argument("--training-keys", type=Path, default=Path("artifacts/dataset/inchikeys.json"))
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()
    if args.ensemble_pattern:
        predictor = OdorEnsemblePredictor(
            checkpoints_from_pattern(args.checkpoint_dir, args.ensemble_pattern),
            args.reference_checkpoint, args.map_dir, args.training_keys,
        )
    elif args.checkpoint:
        predictor = OdorPredictor(args.checkpoint, args.metadata, args.calibration)
    else:
        parser.error("Provide --checkpoint or --ensemble-pattern.")
    print(json.dumps(predictor.predict(args.smiles, args.top_k), indent=2))


if __name__ == "__main__":
    main()
