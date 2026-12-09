"""FastAPI inference service with non-loading health/readiness checks."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

from smell.calibrate import CALIBRATION_SCHEMA_VERSION, sha256_file
from smell.data.featurize import strip_stereo_mol
from smell.predict import MAX_TOP_K, OdorEnsemblePredictor, OdorPredictor, checkpoints_from_pattern

app = FastAPI(
    title="OlfactoMap API",
    description="Stereo-agnostic SMILES-to-odor prediction and final-reference molecular map lookup.",
    version="0.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class PredictionRequest(BaseModel):
    smiles: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=10, ge=1, le=MAX_TOP_K)


def _artifact_paths() -> dict[str, Path]:
    root = Path(os.getenv("SMELL_ARTIFACT_DIR", "artifacts"))
    return {
        "checkpoint_dir": Path(os.getenv("SMELL_CHECKPOINT_DIR", str(root / "checkpoints"))),
        "dataset_dir": Path(os.getenv("SMELL_DATASET_DIR", str(root / "dataset"))),
        "reference_checkpoint": Path(os.getenv("SMELL_REFERENCE_CHECKPOINT", str(root / "checkpoints" / "reference_model.pt"))),
        "map_dir": Path(os.getenv("SMELL_MAP_DIR", str(root / "embeddings"))),
    }


def health_snapshot() -> dict:
    """Report app health and artifact-file readiness without deserializing model weights."""
    paths = _artifact_paths()
    pattern = os.getenv("SMELL_ENSEMBLE_PATTERN", "random_f*_s*.pt")
    checkpoint_dir = paths["checkpoint_dir"]
    checkpoints = sorted(checkpoint_dir.glob(pattern)) if checkpoint_dir.is_dir() else []
    expected_identities = {(fold, seed) for fold in range(5) for seed in (0, 1)}
    ensemble_metadata: list[dict] = []
    configured_label_count = None
    ensemble_files_present = len(checkpoints) == 10
    if ensemble_files_present:
        try:
            for checkpoint in checkpoints:
                metadata_path = checkpoint.with_suffix(".json")
                calibration_path = checkpoint.parent / f"{checkpoint.stem}.calibration.json"
                if not checkpoint.is_file() or not metadata_path.is_file() or not calibration_path.is_file():
                    ensemble_files_present = False
                    break
                info = json.loads(metadata_path.read_text(encoding="utf-8"))
                if info.get("model_role") != "cross_validation_fold_model":
                    ensemble_files_present = False
                    break
                if info.get("checkpoint_sha256") != sha256_file(checkpoint):
                    ensemble_files_present = False
                    break
                if info.get("calibration_sha256") != sha256_file(calibration_path):
                    ensemble_files_present = False
                    break
                calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
                calibration_meta = calibration.get("metadata", {})
                calibration_valid = (
                    calibration.get("schema_version") == CALIBRATION_SCHEMA_VERSION
                    and calibration.get("labels") == info.get("labels")
                    and calibration_meta.get("checkpoint_sha256") == info.get("checkpoint_sha256")
                    and calibration_meta.get("split") == info.get("split")
                    and int(calibration_meta.get("fold", -1)) == int(info.get("fold", -2))
                    and int(calibration_meta.get("seed", -1)) == int(info.get("seed", -2))
                    and calibration_meta.get("fitting_source") == "validation_fold_logits"
                    and calibration_meta.get("feature_schema_version") == info.get("feature_schema_version")
                )
                if not calibration_valid:
                    ensemble_files_present = False
                    break
                ensemble_metadata.append(info)
            identities = {(int(info.get("fold", -1)), int(info.get("seed", -1))) for info in ensemble_metadata}
            ensemble_files_present = ensemble_files_present and identities == expected_identities
            if ensemble_files_present and ensemble_metadata:
                base = ensemble_metadata[0]
                configured_label_count = len(base.get("labels", []))
                if configured_label_count < 1:
                    ensemble_files_present = False
                compatible_fields = (
                    "labels", "split", "feature_schema_version", "standardisation_version",
                    "preprocessing_version", "projection_dim", "model", "dataset_manifest_sha256",
                )
                ensemble_files_present = all(
                    all(info.get(field) == base.get(field) for field in compatible_fields)
                    for info in ensemble_metadata[1:]
                )
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            ensemble_files_present = False
    training_key_index_ready = (paths["dataset_dir"] / "inchikeys.json").is_file()
    if os.getenv("SMELL_CHECKPOINT"):
        single_checkpoint = Path(os.environ["SMELL_CHECKPOINT"])
        single_metadata = Path(os.getenv("SMELL_METADATA", str(single_checkpoint.with_suffix(".json"))))
        try:
            single_info = json.loads(single_metadata.read_text(encoding="utf-8"))
            single_ready = (
                single_checkpoint.is_file()
                and single_info.get("model_role") == "final_full_data_reference_model"
                and int(single_info.get("projection_dim", -1)) == 256
                and isinstance(single_info.get("labels"), list)
                and len(single_info.get("labels", [])) > 0
                and single_info.get("checkpoint_sha256") == sha256_file(single_checkpoint)
            )
            if single_ready:
                configured_label_count = len(single_info["labels"])
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            single_ready = False
        checkpoint_count = int(single_ready)
        model_ready = single_ready
        readiness_mode = "single_final_reference_artifact_metadata"
    else:
        model_ready = ensemble_files_present and training_key_index_ready
        checkpoint_count = len(checkpoints) if model_ready else 0
        readiness_mode = "ten_cv_checkpoint_and_calibration_file_metadata_plus_training_key_index"
    reference_meta_path = paths["reference_checkpoint"].with_suffix(".json")
    reference_metadata: dict = {}
    try:
        reference_metadata = json.loads(reference_meta_path.read_text(encoding="utf-8"))
        reference_ready = (
            paths["reference_checkpoint"].is_file()
            and reference_metadata.get("model_role") == "final_full_data_reference_model"
            and int(reference_metadata.get("projection_dim", -1)) == 256
            and reference_metadata.get("checkpoint_sha256") == sha256_file(paths["reference_checkpoint"])
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        reference_ready = False
    map_meta = paths["map_dir"] / "reference_map.json"
    map_file = paths["map_dir"] / "reference_map.npz"
    reducer_file = paths["map_dir"] / "reference_umap.joblib"
    try:
        map_metadata = json.loads(map_meta.read_text(encoding="utf-8"))
        map_index_ready = (
            map_file.is_file() and reducer_file.is_file()
            and map_metadata.get("model_role") == "final_full_data_reference_model"
            and map_metadata.get("reference_checkpoint_sha256") == reference_metadata.get("checkpoint_sha256")
            and map_metadata.get("feature_schema_version") == reference_metadata.get("feature_schema_version")
            and map_metadata.get("standardisation_version") == reference_metadata.get("standardisation_version")
            and int(map_metadata.get("projection_dim", -1)) == 256
            and map_metadata.get("map_sha256") == sha256_file(map_file)
            and map_metadata.get("umap_model_sha256") == sha256_file(reducer_file)
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        map_index_ready = False
    return {
        "status": "ok",
        "application": {"healthy": True},
        "model": {
            "ready": model_ready,
            "readiness_basis": readiness_mode,
            "checkpoint_count": checkpoint_count,
            "label_count": configured_label_count,
            "reference_model_ready": reference_ready,
            "training_key_index_ready": training_key_index_ready,
            "weights_loaded": False,
        },
        "map_index": {
            "ready": map_index_ready,
            "index_file_ready": map_file.is_file(),
            "map_metadata_ready": map_meta.is_file(),
            "umap_transform_ready": reducer_file.is_file(),
            "coordinate_scope": "final full-data reference model; descriptive visualisation only" if map_index_ready else None,
        },
    }


@lru_cache(maxsize=1)
def get_predictor() -> OdorEnsemblePredictor | OdorPredictor:
    paths = _artifact_paths()
    if os.getenv("SMELL_CHECKPOINT"):
        checkpoint = Path(os.environ["SMELL_CHECKPOINT"])
        calibration = os.getenv("SMELL_CALIBRATION")
        return OdorPredictor(checkpoint, os.getenv("SMELL_METADATA"), calibration)
    pattern = os.getenv("SMELL_ENSEMBLE_PATTERN", "random_f*_s*.pt")
    checkpoints = checkpoints_from_pattern(paths["checkpoint_dir"], pattern)
    return OdorEnsemblePredictor(
        checkpoints, paths["reference_checkpoint"], paths["map_dir"],
        training_keys_path=paths["dataset_dir"] / "inchikeys.json",
    )


@app.get("/health")
def health() -> dict:
    # This endpoint only inspects paths. It intentionally does not load model weights.
    return health_snapshot()


@app.post("/predict")
def predict(request: PredictionRequest) -> dict:
    try:
        predictor = get_predictor()
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        raise HTTPException(status_code=503, detail=f"Prediction artifacts are not ready: {error}") from error
    try:
        if request.top_k > len(predictor.labels):
            raise ValueError(f"top_k cannot exceed the loaded label count ({len(predictor.labels)}).")
        return predictor.predict(request.smiles, request.top_k)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/structure")
def structure(smiles: Annotated[str, Query(min_length=1, max_length=2000)]) -> Response:
    """Render a 2-D RDKit structure without requiring model artifacts."""
    mol = strip_stereo_mol(smiles)
    if mol is None:
        raise HTTPException(status_code=422, detail="Invalid SMILES; RDKit could not parse the molecule.")
    try:
        from rdkit.Chem import Draw, rdDepictor
        rdDepictor.Compute2DCoords(mol)
        image = Draw.MolToImage(mol, size=(520, 340), kekulize=True)
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        return Response(content=buffer.getvalue(), media_type="image/png", headers={"Cache-Control": "no-store"})
    except Exception as error:
        raise HTTPException(status_code=422, detail=f"Could not render molecular structure: {error}") from error


@app.get("/map")
def map_points(limit: Annotated[int, Query(ge=1, le=5000)] = 1500) -> dict:
    """Serve only the final full-data reference model map, never fold OOF coordinates."""
    paths = _artifact_paths()
    metadata_path = paths["map_dir"] / "reference_map.json"
    index_path = paths["map_dir"] / "reference_map.npz"
    if not metadata_path.is_file() or not index_path.is_file():
        raise HTTPException(status_code=503, detail="Final reference map artifacts are unavailable.")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("model_role") != "final_full_data_reference_model":
            raise ValueError("Map metadata is not from the final reference model.")
        if metadata.get("map_file") != index_path.name or metadata.get("umap_model_file") != "reference_umap.joblib":
            raise ValueError("Map metadata references unexpected artifact filenames.")
        if int(metadata.get("projection_dim", -1)) != 256:
            raise ValueError("Reference map projection dimension is not 256.")
        if metadata.get("map_sha256") != sha256_file(index_path):
            raise ValueError("Reference map index checksum does not match metadata.")
        import numpy as np
        with np.load(index_path, allow_pickle=False) as archive:
            coordinates = archive["coordinates"][:limit]
            smiles_values = archive["smiles"][:limit]
            inchikeys = archive["inchikey"][:limit]
        points = [
            {"x": float(coordinates[i, 0]), "y": float(coordinates[i, 1]),
             "smiles": str(smiles_values[i]), "inchikey": str(inchikeys[i])}
            for i in range(len(coordinates))
        ]
        return {"status": "ready", "coordinate_scope": metadata.get("coordinate_scope"),
                "projection_dim": metadata.get("projection_dim"), "points": points,
                "n_points_returned": len(points), "n_points_total": int(metadata.get("n_molecules", len(points)))}
    except (OSError, ValueError, KeyError) as error:
        raise HTTPException(status_code=503, detail=f"Reference map index is incompatible: {error}") from error
