"""FastAPI inference service with non-loading health/readiness checks."""
from __future__ import annotations

import json
import os
import re
import threading
import unicodedata
from collections.abc import Mapping
from contextlib import asynccontextmanager
from difflib import get_close_matches
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field
from rdkit import Chem

from smell.calibrate import CALIBRATION_SCHEMA_VERSION, sha256_file
from smell.data.featurize import strip_stereo_mol
from smell.predict import MAX_TOP_K, OdorEnsemblePredictor, OdorPredictor, checkpoints_from_pattern

_WARMUP_STATUS: dict[str, bool | str | None] = {"enabled": False, "status": "idle", "error": None}
_WARMUP_LOCK = threading.Lock()


def _cors_settings(environ: Mapping[str, str] | None = None) -> tuple[list[str], str | None]:
    """Resolve local and explicitly configured production CORS settings."""
    values = os.environ if environ is None else environ
    origins = values.get("OLF_ALLOWED_ORIGINS") or "http://127.0.0.1:5173,http://localhost:5173"
    allowed_origins = [origin.strip() for origin in origins.split(",") if origin.strip()]
    configured_regex = values.get("OLF_ALLOWED_ORIGIN_REGEX")
    if configured_regex is not None:
        origin_regex = configured_regex or None
    elif values.get("SPACE_ID") or values.get("OLF_PRODUCTION") == "1":
        origin_regex = r"^https://.*\.vercel\.app$"
    else:
        origin_regex = None
    return allowed_origins, origin_regex


def _warmup_worker() -> None:
    with _WARMUP_LOCK:
        _WARMUP_STATUS.update(status="warming", error=None)
    try:
        get_predictor()
        if not _oof_reference():
            raise RuntimeError("Strict OOF prediction cache or reference map is unavailable.")
    except Exception as error:  # Warmup failure must not prevent the API process from serving.
        with _WARMUP_LOCK:
            _WARMUP_STATUS.update(status="failed", error=f"{type(error).__name__}: {error}")
    else:
        with _WARMUP_LOCK:
            _WARMUP_STATUS.update(status="ready", error=None)


@asynccontextmanager
async def lifespan(_application: FastAPI):
    enabled = os.getenv("OLF_WARMUP_ON_STARTUP", "0") == "1"
    with _WARMUP_LOCK:
        _WARMUP_STATUS.update(enabled=enabled, status="warming" if enabled else "idle", error=None)
    if enabled:
        threading.Thread(target=_warmup_worker, name="olfactomap-warmup", daemon=True).start()
    yield


_allowed_origins, _allowed_origin_regex = _cors_settings()
app = FastAPI(
    title="OlfactoMap API",
    description="Stereo-agnostic SMILES-to-odor prediction and final-reference molecular map lookup.",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_origin_regex=_allowed_origin_regex,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class PredictionRequest(BaseModel):
    smiles: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=10, ge=1, le=MAX_TOP_K)


class ConformerRequest(BaseModel):
    smiles: str = Field(min_length=1, max_length=2000)


class MutationRequest(BaseModel):
    smiles: str = Field(min_length=1, max_length=2000)
    operation: str = Field(min_length=1, max_length=64)


class ExploreRequest(PredictionRequest):
    pass


class ResolveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=300)


class BlendRequest(BaseModel):
    smiles_list: list[str] = Field(min_length=2, max_length=4)
    top_k: int = Field(default=10, ge=1, le=MAX_TOP_K)


def _artifact_paths() -> dict[str, Path]:
    root = Path(os.getenv("SMELL_ARTIFACT_DIR", "artifacts"))
    return {
        "checkpoint_dir": Path(os.getenv("SMELL_CHECKPOINT_DIR", str(root / "checkpoints"))),
        "dataset_dir": Path(os.getenv("SMELL_DATASET_DIR", str(root / "dataset"))),
        "reference_checkpoint": Path(os.getenv("SMELL_REFERENCE_CHECKPOINT", str(root / "checkpoints" / "reference_model.pt"))),
        "map_dir": Path(os.getenv("SMELL_MAP_DIR", str(root / "embeddings"))),
    }


_FAMILY_TERMS = {
    "sweet": {"sweet", "vanilla", "caramellic", "honey", "creamy", "chocolate", "cocoa"},
    "fruity": {"fruity", "apple", "peach", "tropical", "berry", "pineapple", "pear"},
    "citrus": {"citrus", "lemon", "orange", "grapefruit", "fresh", "ozone"},
    "floral": {"floral", "rose", "jasmin", "violet", "lavender", "lily", "powdery"},
    "green_herbal": {"green", "herbal", "mint", "grassy", "leafy", "pine", "cooling"},
    "woody_earthy": {"woody", "earthy", "cedar", "sandalwood", "vetiver", "smoky", "mossy"},
    "spicy_roasted": {"spicy", "cinnamon", "clove", "roasted", "coffee", "nutty", "toasted"},
    "sulfurous_savory": {"sulfurous", "garlic", "onion", "meaty", "alliaceous", "cheesy", "fishy", "gassy"},
}


@lru_cache(maxsize=1)
def odor_semantics() -> dict[str, dict]:
    """Load optional curated descriptors without making artifacts mandatory."""
    paths = _artifact_paths()
    labels_path = paths["dataset_dir"] / "labels.json"
    parquet_path = paths["dataset_dir"] / "dataset.parquet"
    if not labels_path.is_file() or not parquet_path.is_file():
        return {}
    try:
        import pandas as pd
        frame = pd.read_parquet(parquet_path)
        descriptor_columns = [column for column in frame.columns if column not in {"smiles", "inchikey"} and not str(column).startswith("fold_")]
        out: dict[str, dict] = {}
        columns = list(frame.columns)
        inchikey_index = columns.index("inchikey")
        descriptor_indexes = [(name, columns.index(name)) for name in descriptor_columns]
        for row in frame.itertuples(index=False, name=None):
            all_descriptors = [name for name, index in descriptor_indexes if row[index] and float(row[index]) > 0]
            lower = {item.lower() for item in all_descriptors}
            family = next((name for name, terms in _FAMILY_TERMS.items() if lower & terms), "other")
            family_terms = _FAMILY_TERMS.get(family, set())
            preferred = [name for name in all_descriptors if name.lower() in family_terms]
            descriptors = (preferred + [name for name in all_descriptors if name not in preferred])[:3]
            out[str(row[inchikey_index]).strip().upper()] = {"family": family, "top_descriptors": descriptors}
        return out
    except (ImportError, OSError, ValueError, KeyError, TypeError):
        return {}


def _semantic_fields(inchikey_value: str) -> dict:
    return odor_semantics().get(inchikey_value.strip().upper(), {"family": "other", "top_descriptors": []})


def _family_for_descriptors(descriptors: list[str]) -> str:
    lowered = {value.casefold() for value in descriptors}
    return next((family for family, terms in _FAMILY_TERMS.items() if lowered & terms), "other")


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
    snapshot = health_snapshot()
    with _WARMUP_LOCK:
        warmup = dict(_WARMUP_STATUS)
    snapshot.update({
        "api_version": "1.0.0",
        "resolver_entries": len(_AROMA_LIBRARY) + len(_SCENT_ALIASES) + len(_MOLECULE_NAME_LIBRARY),
        "blend_ready": True,
        "warmup": warmup,
    })
    return snapshot


@app.post("/predict")
def predict(request: PredictionRequest) -> dict:
    try:
        predictor = get_predictor()
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        raise HTTPException(status_code=503, detail=f"Prediction artifacts are not ready: {error}") from error
    try:
        if request.top_k > len(predictor.labels):
            raise ValueError(f"top_k cannot exceed the loaded label count ({len(predictor.labels)}).")
        result = predictor.predict(request.smiles, request.top_k)
        if isinstance(result.get("map"), dict):
            result["map"]["nearest_neighbours"] = [
                {**item, **_semantic_fields(str(item.get("inchikey", "")))}
                for item in result["map"].get("nearest_neighbours", [])
            ]
        return result
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@lru_cache(maxsize=1)
def _dataset_frame():
    paths = _artifact_paths()
    parquet_path = paths["dataset_dir"] / "dataset.parquet"
    if not parquet_path.is_file():
        return None
    try:
        import pandas as pd
        return pd.read_parquet(parquet_path)
    except (ImportError, OSError, ValueError):
        return None


@lru_cache(maxsize=1)
def _oof_reference() -> dict:
    """Load and validate row-aligned strict OOF exports and final map arrays."""
    import numpy as np
    paths = _artifact_paths()
    index_path = paths["dataset_dir"] / "inchikeys.json"
    if not index_path.is_file():
        return {}
    try:
        keys = [str(key).strip().upper() for key in json.loads(index_path.read_text(encoding="utf-8"))]
        exports = []
        for seed in (0, 1):
            metadata_path = paths["map_dir"] / f"oof_export_random_s{seed}.json"
            prediction_path = paths["map_dir"] / f"predictions_oof_random_s{seed}.npz"
            if not metadata_path.is_file() or not prediction_path.is_file():
                return {}
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("export_type") != "strict_out_of_fold" or metadata.get("split") != "random" or int(metadata.get("seed", -1)) != seed:
                return {}
            with np.load(prediction_path, allow_pickle=False) as archive:
                probabilities = archive["probabilities"].copy()
                folds = archive["fold_values"].copy()
                masks = archive["calibrated_label_mask_by_fold"].copy()
                labels = [str(label) for label in archive["labels"].tolist()]
            if probabilities.shape != (len(keys), len(labels)) or len(folds) != len(keys):
                return {}
            exports.append((probabilities, folds, masks, labels))
        if exports[0][3] != exports[1][3]:
            return {}
        map_path = paths["map_dir"] / "reference_map.npz"
        if not map_path.is_file():
            return {}
        with np.load(map_path, allow_pickle=False) as archive:
            map_keys = [str(key).strip().upper() for key in archive["inchikey"].tolist()]
            smiles = [str(value) for value in archive["smiles"].tolist()]
            coordinates = archive["coordinates"].copy()
            embeddings = archive["embeddings"].copy()
        if keys != map_keys or len(keys) != len(coordinates):
            return {}
        return {"keys": keys, "key_to_row": {key: index for index, key in enumerate(keys)},
                "smiles": smiles, "coordinates": coordinates, "embeddings": embeddings,
                "labels": exports[0][3], "exports": exports}
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return {}


def _strict_oof_result(smiles: str, key: str, top_k: int) -> dict:
    import numpy as np
    reference = _oof_reference()
    if not reference:
        raise HTTPException(status_code=503, detail="Strict OOF prediction artifacts are unavailable or incompatible.")
    row = reference["key_to_row"].get(key)
    if row is None:
        raise HTTPException(status_code=404, detail="Molecule is not present in the curated dataset.")
    labels = reference["labels"]
    if top_k > len(labels):
        raise HTTPException(status_code=422, detail=f"top_k cannot exceed the loaded label count ({len(labels)}).")
    probabilities = []
    calibrated_masks = []
    for values, folds, masks, _ in reference["exports"]:
        probabilities.append(values[row])
        calibrated_masks.append(masks[int(folds[row])])
    combined = np.mean(np.vstack(probabilities), axis=0)
    calibrated = np.all(np.vstack(calibrated_masks), axis=0)
    order = np.argsort(-combined)[:top_k]
    frame = _dataset_frame()
    curated = []
    if frame is not None:
        matching = frame.loc[frame["inchikey"].astype(str).str.strip().str.upper() == key]
        frame_row = matching.iloc[0] if not matching.empty else None
        if frame_row is not None:
            curated = [label for label in labels if label in frame.columns and float(frame_row[label]) > 0]
    distances = np.linalg.norm(reference["embeddings"] - reference["embeddings"][row][None, :], axis=1)
    distances[row] = np.inf
    neighbour_ids = [index for index in np.argsort(distances) if int(index) < len(reference["keys"])][:5]
    neighbours = []
    for index in neighbour_ids:
        neighbour_key = reference["keys"][int(index)]
        neighbours.append({"smiles": reference["smiles"][int(index)], "inchikey": neighbour_key,
                           "distance": float(distances[index]), "x": float(reference["coordinates"][index, 0]),
                           "y": float(reference["coordinates"][index, 1]), **_semantic_fields(neighbour_key)})
    mask_count = int(calibrated.sum())
    return {"canonical_smiles": smiles, "calibration": {"applied": mask_count > 0,
            "status": "strict_oof_calibrated" if mask_count == len(labels) else "strict_oof_partially_calibrated",
            "calibrated_label_count": mask_count}, "artifact_versions": {"projection_dim": 256, "oof_split": "random", "oof_seeds": 2},
            "prediction_source": "strict_oof_in_dataset", "scientific_note": "Strict row-level out-of-fold predictions averaged across two random-split seeds; each contributing fold model excluded this molecule from training. Coordinates are the separate full-data reference UMAP and are descriptive only.",
            "curated_descriptors": curated,
            "predictions": [{"descriptor": labels[int(index)], "probability": float(combined[index]), "calibrated": bool(calibrated[index])} for index in order],
            "map": {"status": "ready", "position": {"x": float(reference["coordinates"][row, 0]), "y": float(reference["coordinates"][row, 1])},
                    "coordinate_scope": "final full-data reference model; descriptive visualisation only", "nearest_neighbours": neighbours}}


@app.post("/explore")
def explore(request: ExploreRequest) -> dict:
    mol = strip_stereo_mol(request.smiles)
    if mol is None:
        raise HTTPException(status_code=422, detail="Invalid SMILES; RDKit could not parse the molecule.")
    smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    try:
        key = Chem.MolToInchiKey(mol).strip().upper()
    except Exception as error:
        raise HTTPException(status_code=422, detail="Could not calculate the molecule InChIKey.") from error
    paths = _artifact_paths()
    key_path = paths["dataset_dir"] / "inchikeys.json"
    if key_path.is_file():
        try:
            training_keys = {str(value).strip().upper() for value in json.loads(key_path.read_text(encoding="utf-8"))}
        except (OSError, ValueError, TypeError):
            training_keys = set()
        if key in training_keys:
            return _strict_oof_result(smiles, key, request.top_k)
    try:
        predictor = get_predictor()
        if request.top_k > len(predictor.labels):
            raise ValueError(f"top_k cannot exceed the loaded label count ({len(predictor.labels)}).")
        result = predictor.predict(smiles, request.top_k)
        result["prediction_source"] = "cv_ensemble_unseen"
        result["scientific_note"] = "Ten-model validation-calibrated CV ensemble prediction for an unseen molecule; reference coordinates are full-data descriptive visualization only."
        result["map"]["nearest_neighbours"] = [{**item, **_semantic_fields(str(item.get("inchikey", "")))} for item in result["map"].get("nearest_neighbours", [])]
        return result
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        raise HTTPException(status_code=503 if isinstance(error, FileNotFoundError | RuntimeError) else 422, detail=f"Could not explore molecule: {error}") from error


@app.post("/blend")
def blend(request: BlendRequest) -> dict:
    results = []
    for smiles in request.smiles_list:
        try:
            results.append(explore(ExploreRequest(smiles=smiles, top_k=MAX_TOP_K)))
        except HTTPException:
            raise
        except Exception as error:
            raise HTTPException(status_code=422, detail=f"Could not resolve blend ingredient: {error}") from error
    vectors = []
    for result in results:
        lookup = {item["descriptor"]: float(item["probability"]) for item in result["predictions"]}
        vectors.append(lookup)
    descriptors = sorted({label for vector in vectors for label in vector}, key=lambda label: -sum(vector.get(label, 0.0) for vector in vectors) / len(vectors))
    blended = [{"descriptor": label, "probability": sum(vector.get(label, 0.0) for vector in vectors) / len(vectors),
                "contributions": [{"canonical_smiles": result["canonical_smiles"], "probability": vector.get(label, 0.0)} for result, vector in zip(results, vectors, strict=True)]}
               for label in descriptors[:request.top_k]]
    positions = [result.get("map", {}).get("position") for result in results]
    available = [position for position in positions if position is not None]
    position = {"x": sum(item["x"] for item in available) / len(available), "y": sum(item["y"] for item in available) / len(available)} if available else None
    title = " · ".join(item["descriptor"].upper() for item in blended[:3])
    dominant = _family_for_descriptors([item["descriptor"] for item in blended[:10]])
    return {"blended_predictions": blended, "blended_position": position, "dominant_family": dominant,
            "accord_title": title, "ingredients": [{"smiles": request.smiles_list[index], "canonical_smiles": result["canonical_smiles"],
            "top_descriptor": result["predictions"][0]["descriptor"], "family": _family_for_descriptors([item["descriptor"] for item in result["predictions"][:5]]),
            "prediction_source": result.get("prediction_source", "unknown")} for index, result in enumerate(results)],
            "scope_note": "Blended probabilities are the arithmetic mean of calibrated model outputs. The coordinate is a linear centroid in the full-data reference UMAP and is an exploratory visual approximation, not a new model prediction."}


_AROMA_LIBRARY = {
    "blackcurrant": ("Blackcurrant / Cassis", "Tart berry lift over the unmistakable sulfurous blackcurrant-bud note.", [("4-Methoxy-2-methyl-2-butanethiol", "COCC(C)(C)S", "Signature blackcurrant bud"), ("Ethyl butyrate", "CCCC(=O)OCC", "Juicy berry lift"), ("Linalool", "CC(C)=CCCC(C)(O)C=C", "Floral-berry depth")]),
    "limonene": ("Limonene", "Bright citrus peel with a fresh, terpenic lift.", [("Limonene", "CC1=CCC(CC1)C(=C)C", "Citrus peel")]),
    "eugenol": ("Eugenol", "Clove warmth with a sweet, spicy floral edge.", [("Eugenol", "COc1cc(CC=C)ccc1O", "Clove bud")]),
    "ice cream": ("Ice Cream", "A creamy vanilla scoop with buttery dairy and a fruity lift.", [("Vanillin", "COc1cc(C=O)ccc1O", "Creamy vanilla base"), ("Diacetyl", "CC(=O)C(=O)C", "Rich buttery dairy"), ("Delta-Decalactone", "CCCCCC1CCCC(=O)O1", "Creamy milk fat"), ("Ethyl butyrate", "CCCC(=O)OCC", "Sweet fruity lift")]),
    "coffee": ("Coffee", "Roasted, nutty and softly smoky aroma molecules.", [("Furfuryl mercaptan", "SCc1ccco1", "Fresh roasted coffee"), ("2-Ethyl-3,5-dimethylpyrazine", "CCc1nc(C)cc(C)n1", "Roasted nutty note"), ("Guaiacol", "COc1ccccc1O", "Warm smoky edge")]),
    "rain": ("Rain / Petrichor", "Wet earth and the cool scent of a damp forest floor.", [("Geosmin", "CC1CCCC2(C)CCCCC12O", "Wet earth after rain"), ("1-Octen-3-ol", "CCCCCC(O)C=C", "Damp forest floor")]),
    "orange": ("Orange / Citrus", "Bright peel oils with a crisp, sparkling lift.", [("Limonene", "CC1=CCC(CC1)C(=C)C", "Citrus peel"), ("Octanal", "CCCCCCCC=O", "Fresh orange zest")]),
    "lemon": ("Lemon", "A tart, green citrus peel accord.", [("Limonene", "CC1=CCC(CC1)C(=C)C", "Citrus peel"), ("Citral", "CC(C)=CCCC(C)=CC=O", "Lemony brightness")]),
    "vanilla": ("Vanilla", "Warm, creamy sweetness built around vanillin.", [("Vanillin", "COc1cc(C=O)ccc1O", "Vanilla bean"), ("Ethyl vanillin", "CCOCc1cc(C=O)ccc1O", "Sweet vanilla depth")]),
    "chocolate": ("Chocolate", "Cocoa warmth with roasted, nutty facets.", [("Vanillin", "COc1cc(C=O)ccc1O", "Sweet cocoa warmth"), ("2,3,5-Trimethylpyrazine", "Cc1nc(C)c(C)nc1", "Roasted cocoa")]),
    "mango": ("Mango", "Juicy tropical fruit and soft lactonic sweetness.", [("Ethyl butyrate", "CCCC(=O)OCC", "Juicy tropical lift"), ("Limonene", "CC1=CCC(CC1)C(=C)C", "Bright fruit peel")]),
    "pineapple": ("Pineapple", "Sparkling fruity esters with a juicy tropical edge.", [("Ethyl butyrate", "CCCC(=O)OCC", "Pineapple-like fruit"), ("Ethyl hexanoate", "CCCCCC(=O)OCC", "Juicy sweet ester")]),
    "strawberry": ("Strawberry", "Sweet berry, green leaf and soft candy notes.", [("Ethyl butyrate", "CCCC(=O)OCC", "Berry-like lift"), ("Methyl anthranilate", "COC(=O)c1ccccc1N", "Sweet grape berry")]),
    "banana": ("Banana", "A familiar fruity ester with ripe creamy sweetness.", [("Isoamyl acetate", "CC(=O)OCC(C)CC", "Banana ester"), ("Ethyl butyrate", "CCCC(=O)OCC", "Fruity lift")]),
    "apple": ("Apple", "Crisp fruit skin with a fresh, juicy ester note.", [("Ethyl butyrate", "CCCC(=O)OCC", "Juicy fruit"), ("Hexyl acetate", "CC(=O)OCCCCCC", "Fresh apple skin")]),
    "peach": ("Peach", "Velvety lactone and ripe stone fruit.", [("Gamma-undecalactone", "CCCCCCCCC1CCC(=O)O1", "Peach skin"), ("Linalool", "CC(=CCC(C)(C)O)C=C", "Floral fruit lift")]),
    "rose": ("Rose", "Petal-rich floral notes with a soft honeyed edge.", [("2-Phenylethanol", "OCCc1ccccc1", "Fresh rose petals"), ("Geraniol", "CC(=CCC/C(=C/CO)/C)C", "Rosy-green lift")]),
    "jasmine": ("Jasmine", "Airy white florals with a warm indolic depth.", [("Benzyl acetate", "CC(=O)OCc1ccccc1", "Jasmine petals"), ("2-Phenylethanol", "OCCc1ccccc1", "Soft floral body")]),
    "lavender": ("Lavender", "Aromatic herbs, clean florals and cool freshness.", [("Linalool", "CC(=CCC(C)(C)O)C=C", "Lavender floral"), ("Linalyl acetate", "CC(=CCC(C)(C)OC(=O)C)C=C", "Soft herbal freshness")]),
    "mint": ("Mint", "Green, cool and gently camphoraceous.", [("Menthol", "CC(C)C1CCC(C)CC1O", "Cool mint"), ("Limonene", "CC1=CCC(CC1)C(=C)C", "Green citrus lift")]),
    "peppermint": ("Peppermint", "Cool mint with an invigorating green edge.", [("Menthol", "CC(C)C1CCC(C)CC1O", "Cooling mint"), ("Menthone", "CC(C)C1CCC(C)C(=O)C1", "Peppermint body")]),
    "garlic": ("Garlic", "Sharp sulfur chemistry with a savory alliaceous character.", [("Allyl isothiocyanate", "C=CCN=C=S", "Pungent garlic family"), ("Dimethyl sulfide", "CSC", "Savory sulfur")]),
    "onion": ("Onion", "Savory sulfur notes with green sharpness.", [("Dimethyl sulfide", "CSC", "Alliaceous sulfur"), ("Allyl isothiocyanate", "C=CCN=C=S", "Sharp green edge")]),
    "popcorn": ("Popcorn", "Toasty buttery notes with warm roasted grain.", [("Diacetyl", "CC(=O)C(=O)C", "Buttery popcorn"), ("2-Acetyl-1-pyrroline", "CC(=O)C1=CCCN1", "Toasted grain")]),
    "fresh bread": ("Fresh Bread", "Warm crust, toasted grain and buttery air.", [("2-Acetyl-1-pyrroline", "CC(=O)C1=CCCN1", "Fresh bread crust"), ("Diacetyl", "CC(=O)C(=O)C", "Warm buttery crumb")]),
    "butter": ("Butter", "Creamy dairy fat with a rich buttery top note.", [("Diacetyl", "CC(=O)C(=O)C", "Butter aroma"), ("Delta-Decalactone", "CCCCCC1CCCC(=O)O1", "Creamy dairy fat")]),
    "cheese": ("Cheese", "Cultured dairy, savory acids and buttery richness.", [("Diacetyl", "CC(=O)C(=O)C", "Buttery dairy"), ("Butyric acid", "CCCC(=O)O", "Cultured cheese note")]),
    "campfire": ("Campfire / Smoke", "Dry wood smoke with a warm phenolic ember.", [("Guaiacol", "COc1ccccc1O", "Smoky wood"), ("Syringol", "COc1cc(OC)c(O)cc1", "Soft campfire ember")]),
    "pine forest": ("Pine Forest", "Resinous needles, green air and cool woods.", [("Alpha-pinene", "CC1=CCC2CC1C2(C)C", "Pine resin"), ("Limonene", "CC1=CCC(CC1)C(=C)C", "Citrus-green air")]),
    "cut grass": ("Cut Grass", "Fresh green leaves and damp garden air.", [("cis-3-Hexenol", "CCCCC=CCO", "Fresh cut leaves"), ("1-Octen-3-ol", "CCCCCC(O)C=C", "Damp green earth")]),
    "cinnamon": ("Cinnamon", "Warm spice with sweet woody aromatic notes.", [("Cinnamaldehyde", "O=CC=CC1=CC=CC=C1", "Cinnamon bark"), ("Eugenol", "COc1cc(CC=C)ccc1O", "Clove-like warmth")]),
    "clove": ("Clove", "A rich spicy floral accord centered on eugenol.", [("Eugenol", "COc1cc(CC=C)ccc1O", "Clove bud"), ("Vanillin", "COc1cc(C=O)ccc1O", "Sweet warmth")]),
    "chai": ("Chai", "A layered cup of sweet spice and warm aromatics.", [("Cinnamaldehyde", "O=CC=CC1=CC=CC=C1", "Cinnamon spice"), ("Eugenol", "COc1cc(CC=C)ccc1O", "Clove"), ("Vanillin", "COc1cc(C=O)ccc1O", "Creamy sweetness")]),
    "honey": ("Honey", "Golden floral sweetness with a warm balsamic body.", [("Phenylacetic acid", "O=C(O)Cc1ccccc1", "Honeyed floral"), ("Vanillin", "COc1cc(C=O)ccc1O", "Golden warmth")]),
    "caramel": ("Caramel", "Cooked sugar, buttery cream and soft vanilla.", [("Vanillin", "COc1cc(C=O)ccc1O", "Sweet vanilla"), ("Diacetyl", "CC(=O)C(=O)C", "Buttery caramel")]),
    "coconut": ("Coconut", "Creamy lactone with a soft tropical fruit note.", [("Delta-Decalactone", "CCCCCC1CCCC(=O)O1", "Creamy coconut"), ("Ethyl butyrate", "CCCC(=O)OCC", "Tropical lift")]),
    "ocean": ("Ocean / Sea", "Cool marine air with mineral green freshness.", [("1-Octen-3-ol", "CCCCCC(O)C=C", "Cool damp air"), ("Limonene", "CC1=CCC(CC1)C(=C)C", "Fresh citrus breeze")]),
    "leather": ("Leather", "Dry, warm hide with smoky and woody facets.", [("Guaiacol", "COc1ccccc1O", "Smoky leather"), ("Isovaleric acid", "CC(C)CC(=O)O", "Worn hide facet")]),
    "tobacco": ("Tobacco", "Dry leaf, honeyed warmth and a soft smoke edge.", [("Vanillin", "COc1cc(C=O)ccc1O", "Sweet cured leaf"), ("Guaiacol", "COc1ccccc1O", "Smoky tobacco")]),
    "sandalwood": ("Sandalwood", "Creamy woods with a soft, warm amber profile.", [("Santalol", "CC1(C)CCC(C(C)(C)O)C1", "Creamy sandalwood"), ("Guaiacol", "COc1ccccc1O", "Warm wood")]),
    "cedar": ("Cedar", "Dry pencil shavings, resin and clean woods.", [("Cedrol", "CC1(C)CCC2(C1CCC2O)C", "Cedarwood"), ("Alpha-pinene", "CC1=CCC2CC1C2(C)C", "Resinous lift")]),
    "cucumber": ("Cucumber", "Watery green freshness with a cool skin note.", [("cis-3-Hexenol", "CCCCC=CCO", "Green cucumber skin"), ("1-Octen-3-ol", "CCCCCC(O)C=C", "Watery freshness")]),
    "mushroom": ("Mushroom", "Damp earth, forest floor and soft green notes.", [("1-Octen-3-ol", "CCCCCC(O)C=C", "Mushroom note"), ("Geosmin", "CC1CCCC2(C)CCCCC12O", "Damp earth")]),
    "basil": ("Basil", "Green herb, clove and fresh garden aromatics.", [("Eugenol", "COc1cc(CC=C)ccc1O", "Clove-like basil"), ("Linalool", "CC(=CCC(C)(C)O)C=C", "Green floral lift")]),
    "ginger": ("Ginger", "Fresh spice with citrus brightness and warm wood.", [("Zingerone", "COc1cc(CC(=O)CC)c(O)cc1", "Warm ginger spice"), ("Limonene", "CC1=CCC(CC1)C(=C)C", "Citrus lift")]),
    "peanut butter": ("Peanut Butter", "Roasted nut, warm grain and creamy richness.", [("2-Ethyl-3,5-dimethylpyrazine", "CCc1nc(C)cc(C)n1", "Roasted peanut"), ("Diacetyl", "CC(=O)C(=O)C", "Creamy richness")]),
    "wine": ("Wine", "Fruity fermentation notes with a soft floral edge.", [("Ethyl butyrate", "CCCC(=O)OCC", "Fruity wine"), ("2-Phenylethanol", "OCCc1ccccc1", "Floral fermentation")]),
    "whiskey": ("Whiskey", "Oak warmth, toasted grain and a little vanilla.", [("Vanillin", "COc1cc(C=O)ccc1O", "Oak vanilla"), ("Guaiacol", "COc1ccccc1O", "Toasted barrel")]),
    "cotton candy": ("Cotton Candy", "Airy spun sugar with a clean vanilla sweetness.", [("Vanillin", "COc1cc(C=O)ccc1O", "Vanilla sugar"), ("Ethyl vanillin", "CCOCc1cc(C=O)ccc1O", "Sweet confection")]),
    "marshmallow": ("Marshmallow", "Soft vanilla, warm sugar and creamy air.", [("Vanillin", "COc1cc(C=O)ccc1O", "Soft vanilla"), ("Diacetyl", "CC(=O)C(=O)C", "Creamy center")]),
    "lemonade": ("Lemonade", "Bright lemon peel, citrus juice and clean sweetness.", [("Citral", "CC(C)=CCCC(C)=CC=O", "Lemon zest"), ("Limonene", "CC1=CCC(CC1)C(=C)C", "Citrus peel")]),
    "green tea": ("Green Tea", "Leafy freshness, soft herbs and a light floral note.", [("Linalool", "CC(=CCC(C)(C)O)C=C", "Tea floral"), ("cis-3-Hexenol", "CCCCC=CCO", "Fresh green leaf")]),
}

# Search aliases map human names (including botanical Latin) to a curated aroma
# entry. The constituent structures remain real molecules from the library.
_SCENT_ALIASES = {
    "black currant": "blackcurrant", "cassis": "blackcurrant", "ribes nigrum": "blackcurrant",
    "rubus idaeus": "strawberry", "fragaria": "strawberry", "raspberry": "strawberry",
    "blueberry": "strawberry", "blackberry": "strawberry", "passionfruit": "mango", "passiflora": "mango",
    "lychee": "mango", "mangifera indica": "mango", "apricot": "peach", "cherry": "chocolate",
    "green apple": "apple", "pear": "apple", "fig": "peach", "watermelon": "mango", "grape": "wine",
    "grapefruit": "orange", "bergamot": "lemon", "citrus bergamia": "lemon", "blood orange": "orange",
    "yuzu": "lemon", "lime": "lemon", "lavandula": "lavender", "jasminum": "jasmine",
    "rosa damascena": "rose", "geranium": "rose", "ylang ylang": "jasmine", "neroli": "orange",
    "orange blossom": "orange", "violet": "rose", "iris": "lavender", "orris": "lavender",
    "santalum album": "sandalwood", "cedarwood": "cedar", "cedrus": "cedar", "vetiver": "sandalwood",
    "patchouli": "sandalwood", "oud": "sandalwood", "agarwood": "sandalwood", "oakmoss": "mushroom",
    "frankincense": "sandalwood", "myrrh": "sandalwood", "pinus": "pine forest", "pine": "pine forest",
    "eucalyptus": "mint", "rosemary": "basil", "ocimum basilicum": "basil", "thyme": "basil",
    "sage": "basil", "chamomile": "lavender", "lemongrass": "lemon", "elettaria cardamomum": "chai",
    "cardamom": "chai", "crocus sativus": "honey", "saffron": "honey", "nutmeg": "chai",
    "star anise": "chai", "black pepper": "ginger", "turmeric": "ginger", "vanilla planifolia": "vanilla",
    "matcha": "green tea", "earl grey": "green tea", "espresso": "coffee", "cocoa": "chocolate",
    "dark chocolate": "chocolate", "salted caramel": "caramel", "maple syrup": "honey", "tiramisu": "coffee",
    "baklava": "honey", "biryani": "chai", "croissant": "fresh bread", "cheddar cheese": "cheese",
    "hazelnut": "peanut butter", "almond": "peanut butter", "pistachio": "peanut butter", "bourbon": "whiskey",
    "rum": "whiskey", "red wine": "wine", "petrichor": "rain", "sea breeze": "ocean", "sea": "ocean",
    "woodsmoke": "campfire", "forest floor": "mushroom", "hay": "fresh bread", "old books": "leather",
    "library": "leather", "incense": "sandalwood", "vanilla bean": "vanilla", "orange peel": "orange",
    "lemon peel": "lemon", "roasted coffee": "coffee", "coffee bean": "coffee", "freshly baked bread": "fresh bread",
    "milk": "ice cream", "icecream": "ice cream", "cinnamon bark": "cinnamon", "clove bud": "clove",
    "pepper": "ginger", "mint leaf": "mint", "pine forest": "pine forest", "citrus": "orange",
    "smoke": "campfire", "sea air": "ocean", "wet earth": "rain", "fresh grass": "cut grass",
    "strawberry fruit": "strawberry", "wild berry": "strawberry", "tropical fruit": "mango",
}

_SCENT_ALIASES.update({
    "cranberry": "strawberry", "plum": "peach", "pomegranate": "wine", "cantaloupe": "mango",
    "red apple": "apple", "guava": "mango", "papaya": "mango", "mandarin": "orange", "tangerine": "orange",
    "chocolate ice cream": "chocolate",
    "butterscotch": "caramel", "cookies and cream": "ice cream", "milk chocolate": "chocolate",
    "white chocolate": "chocolate", "brownie": "chocolate", "toffee": "caramel", "fudge": "chocolate",
    "cupcake": "vanilla", "donut": "fresh bread", "cinnamon roll": "cinnamon", "apple pie": "cinnamon",
    "cheesecake": "ice cream", "creme brulee": "caramel", "bubblegum": "cotton candy", "waffle": "fresh bread",
    "pancake": "fresh bread", "shampoo": "shampoo", "fruity shampoo": "shampoo", "herbal shampoo": "shampoo",
    "floral shampoo": "shampoo", "coconut shampoo": "shampoo", "mint shampoo": "shampoo", "soap": "soap",
    "lavender soap": "lavender soap", "clean laundry": "fresh linen", "fresh linen": "fresh linen",
    "baby powder": "baby powder", "sunscreen": "sunscreen", "perfume": "floral perfume",
    "floral perfume": "floral perfume", "woody perfume": "woody perfume", "citrus cologne": "orange",
    "amber perfume": "woody perfume", "musk perfume": "vanilla", "oud perfume": "sandalwood",
    "vanilla perfume": "vanilla", "rose water": "rose", "aftershave": "citrus cologne",
    "hand cream": "vanilla", "scented candle": "vanilla", "mint toothpaste": "mint",
    "peony": "rose", "lily": "jasmine", "magnolia": "jasmine", "gardenia": "jasmine",
    "tuberose": "jasmine", "hibiscus": "rose", "lotus": "jasmine", "amber": "sandalwood", "musk": "vanilla",
    "spearmint": "mint", "cappuccino": "coffee", "cola": "caramel", "mojito": "lemonade",
    "pina colada": "coconut", "forest": "pine forest", "ocean breeze": "ocean", "fresh cut grass": "cut grass",
    "raspberry fruit": "strawberry", "ripe strawberry": "strawberry", "wild blueberry": "strawberry",
    "blackberry fruit": "strawberry", "tart cranberry": "strawberry", "sweet cherry": "chocolate",
    "ripe mango": "mango", "tropical pineapple": "pineapple", "passion fruit": "mango", "fresh lychee": "mango",
    "juicy peach": "peach", "ripe apricot": "peach", "fresh plum": "peach", "fresh fig": "peach",
    "ripe pomegranate": "wine", "fresh watermelon": "mango", "sweet melon": "mango", "ripe banana": "banana",
    "crisp green apple": "apple", "red apple fruit": "apple", "ripe pear": "apple", "concord grape": "wine",
    "fresh guava": "mango", "ripe papaya": "mango", "coconut cream": "coconut", "fresh lemon": "lemon",
    "fresh lime": "lemon", "sweet orange": "orange", "mandarin orange": "orange", "tangerine peel": "orange",
    "pink grapefruit": "orange", "italian bergamot": "lemon", "japanese yuzu": "lemon",
    "dark cocoa": "chocolate", "baking chocolate": "chocolate", "sweet caramel": "caramel",
    "salted toffee": "caramel", "vanilla marshmallow": "marshmallow", "spun sugar": "cotton candy",
    "freshly baked croissant": "fresh bread", "buttered popcorn": "popcorn",
    "mint soap": "mint", "coconut soap": "coconut",
    "lavender shampoo": "lavender", "fresh laundry": "fresh linen", "linen": "fresh linen",
    "talcum powder": "baby powder", "sun lotion": "sunscreen", "suntan lotion": "sunscreen",
    "eau de parfum": "floral perfume", "eau de toilette": "citrus cologne", "men perfume": "woody perfume",
    "women perfume": "floral perfume", "rose perfume": "rose", "oud fragrance": "sandalwood",
    "amber fragrance": "woody perfume", "white musk": "vanilla", "rose petal": "rose", "damask rose": "rose",
    "jasmine flower": "jasmine", "true lavender": "lavender", "lavender flower": "lavender",
    "orange flower": "orange", "ylang ylang flower": "jasmine", "pink peony": "rose",
    "white lily": "jasmine", "sweet violet": "rose", "orris root": "lavender", "magnolia flower": "jasmine",
    "gardenia flower": "jasmine", "fresh tuberose": "jasmine", "roman chamomile": "lavender",
    "pine wood": "pine forest", "cedar wood": "cedar", "sandalwood oil": "sandalwood",
    "fresh eucalyptus": "mint", "fresh peppermint": "peppermint", "fresh spearmint": "mint",
    "sweet basil": "basil", "fresh rosemary": "basil", "lemon thyme": "basil", "fresh sage": "basil",
    "fresh lemongrass": "lemon", "green cardamom": "chai", "red saffron": "honey",
    "ground cinnamon": "cinnamon", "whole clove": "clove", "fresh ginger": "ginger",
    "cracked black pepper": "ginger", "dark roast coffee": "coffee", "fresh espresso": "coffee",
    "earl grey tea": "green tea", "fresh matcha": "green tea", "sparkling lemonade": "lemonade",
    "spiced chai": "chai", "aged whiskey": "whiskey", "oak barrel bourbon": "whiskey",
    "aged rum": "whiskey", "dry red wine": "wine", "wet forest floor": "mushroom",
    "rain on earth": "rain", "smoky campfire": "campfire", "old library books": "leather",
})

_AROMA_LIBRARY.update({
    "shampoo": ("Fresh Shampoo", "Clean floral freshness with soft citrus and green notes.", [("Linalool", "CC(C)=CCCC(C)(O)C=C", "Fresh floral lift"), ("Limonene", "CC1=CCC(CC1)C(=C)C", "Citrus freshness"), ("cis-3-Hexenol", "CCCCC=CCO", "Green clean note")]),
    "soap": ("Clean Soap", "A gentle clean accord with floral and citrus facets.", [("Linalool", "CC(C)=CCCC(C)(O)C=C", "Clean floral"), ("Limonene", "CC1=CCC(CC1)C(=C)C", "Bright freshness")]),
    "lavender soap": ("Lavender Soap", "Soft lavender floral with a clean herbal finish.", [("Linalool", "CC(C)=CCCC(C)(O)C=C", "Lavender floral"), ("Eugenol", "COc1cc(CC=C)ccc1O", "Warm clean spice")]),
    "fresh linen": ("Fresh Linen", "Airy green freshness associated with clean, sun-dried fabric.", [("cis-3-Hexenol", "CCCCC=CCO", "Fresh green air"), ("Linalool", "CC(C)=CCCC(C)(O)C=C", "Soft floral clean")]),
    "baby powder": ("Baby Powder", "Soft vanilla and floral powder notes.", [("Vanillin", "COc1cc(C=O)ccc1O", "Soft vanilla"), ("Linalool", "CC(C)=CCCC(C)(O)C=C", "Powdery floral")]),
    "sunscreen": ("Sunscreen", "Creamy coconut and citrus notes evoking warm sun lotion.", [("Delta-Decalactone", "CCCCCC1CCCC(=O)O1", "Creamy coconut"), ("Limonene", "CC1=CCC(CC1)C(=C)C", "Citrus lift")]),
    "floral perfume": ("Floral Perfume", "A perfumery-inspired floral accord with rose and jasmine facets.", [("2-Phenylethanol", "OCCc1ccccc1", "Rose petal"), ("Benzyl acetate", "CC(=O)OCc1ccccc1", "Jasmine floral"), ("Linalool", "CC(C)=CCCC(C)(O)C=C", "Floral lift")]),
    "woody perfume": ("Woody Perfume", "A warm woody accord with sandalwood and smoky aromatic facets.", [("Santalol", "CC1(C)CCC(C(C)(C)O)C1", "Creamy wood"), ("Guaiacol", "COc1ccccc1O", "Warm aromatic depth")]),
    "citrus cologne": ("Citrus Cologne", "Bright citrus freshness with a clean aromatic lift.", [("Limonene", "CC1=CCC(CC1)C(=C)C", "Citrus peel"), ("Linalool", "CC(C)=CCCC(C)(O)C=C", "Floral freshness")]),
})


def _normalize_scent_text(value: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", ascii_text.casefold()).split())

_MOLECULE_NAME_LIBRARY = {
    "vanillin": ("Vanillin", "COc1cc(C=O)ccc1O", "Vanilla bean"),
    "vanillian": ("Vanillin", "COc1cc(C=O)ccc1O", "Common spelling correction"),
    "limonene": ("Limonene", "CC1=CCC(CC1)C(=C)C", "Citrus peel"),
    "d limonene": ("Limonene", "CC1=CCC(CC1)C(=C)C", "Citrus peel"),
    "eugenol": ("Eugenol", "COc1cc(CC=C)ccc1O", "Clove bud"),
    "butyl vanillin": ("Butyl-Vanillin", "CCCCOc1cc(C=O)ccc1O", "Creamy vanilla depth"),
    "diacetyl": ("Diacetyl", "CC(=O)C(=O)C", "Rich butter"),
    "delta decalactone": ("Delta-Decalactone", "CCCCCC1CCCC(=O)O1", "Milky cream"),
    "furfuryl mercaptan": ("Furfuryl Mercaptan", "SCc1ccco1", "Roasted coffee"),
    "dimethylpyrazine": ("Dimethylpyrazine", "CCc1nc(C)cc(C)n1", "Toasted nut"),
    "2 ethyl 3 5 dimethylpyrazine": ("Dimethylpyrazine", "CCc1nc(C)cc(C)n1", "Toasted nut"),
    "guaiacol": ("Guaiacol", "COc1ccccc1O", "Warm smoke"),
    "citral": ("Citral", "CC(C)=CCCC(C)=CC=O", "Bright lemon"),
    "cinnamaldehyde": ("Cinnamaldehyde", "O=CC=Cc1ccccc1", "Sweet cinnamon"),
    "geosmin": ("Geosmin", "CC1CCCC2(C)CCCCC12O", "Wet earth"),
    "menthol": ("Menthol", "CC1CCC(C(C)C)C(O)C1", "Cool peppermint"),
    "isoamyl acetate": ("Isoamyl Acetate", "CC(=O)OCCC(C)C", "Ripe banana"),
    "1 octen 3 ol": ("1-Octen-3-ol", "CCCCCC(O)C=C", "Damp forest"),
    "ethyl butyrate": ("Ethyl Butyrate", "CCCC(=O)OCC", "Juicy fruit"),
    "linalool": ("Linalool", "CC(C)=CCCC(C)(O)C=C", "Floral citrus"),
    "benzaldehyde": ("Benzaldehyde", "O=Cc1ccccc1", "Cherry almond"),
    "methyl anthranilate": ("Methyl Anthranilate", "COC(=O)c1ccccc1N", "Grape floral"),
    "gamma undecalactone": ("Gamma-Undecalactone", "CCCCCCC1CCC(=O)O1", "Peach lactone"),
    "coumarin": ("Coumarin", "O=c1ccc2ccccc2o1", "Tonka hay"),
    "maltol": ("Maltol", "Cc1c(O)c(=O)cco1", "Caramel sugar"),
    "sotolon": ("Sotolon", "CC1=C(O)C(=O)OC1C", "Maple fenugreek"),
    "2 acetyl 1 pyrroline": ("2-Acetyl-1-pyrroline", "CC(=O)C1=NCCC1", "Toasted grain"),
    "eucalyptol": ("Eucalyptol", "CC1(C)C2CCC(C)(O1)CC2", "Eucalyptus"),
    "alpha pinene": ("Alpha-Pinene", "CC1=CCC2CC1C2(C)C", "Pine resin"),
    "indole": ("Indole", "c1ccc2[nH]ccc2c1", "Jasmine depth"),
    "methyl salicylate": ("Methyl Salicylate", "COC(=O)c1ccccc1O", "Wintergreen"),
    "beta ionone": ("Beta-Ionone", "CC1=C(C(CCC1)(C)C)/C=C/C(=O)C", "Violet raspberry"),
}


def _name_query_key(value: str) -> str:
    normalized = value.casefold().replace("α", "alpha").replace("β", "beta").replace("γ", "gamma").replace("δ", "delta")
    return " ".join(normalized.replace("-", " ").replace("_", " ").split())


def _ingredient_payload(items: list[tuple[str, str, str]]) -> list[dict]:
    valid: list[tuple[str, str, str, str]] = []
    seen: set[str] = set()
    for name, smiles, note in items:
        molecule = strip_stereo_mol(smiles)
        if molecule is None:
            continue
        canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=False)
        if canonical not in seen:
            valid.append((name, canonical, note, canonical))
            seen.add(canonical)
    total = len(valid)
    return [{"name": name, "smiles": smiles, "role": note, "note": note, "proportion": round(1 / total, 3)}
            for name, smiles, note, _canonical in valid] if total else []


def _compose_catalog_matches(normalized_query: str) -> list[str]:
    terms: dict[str, str] = {_normalize_scent_text(key): key for key in _AROMA_LIBRARY}
    terms.update({_normalize_scent_text(alias): target for alias, target in _SCENT_ALIASES.items()})
    remaining = normalized_query
    matches: list[str] = []
    for term, target in sorted(terms.items(), key=lambda item: len(item[0]), reverse=True):
        if not term or target not in _AROMA_LIBRARY or target in matches:
            continue
        pattern = rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])"
        if re.search(pattern, remaining):
            matches.append(target)
            remaining = re.sub(pattern, " ", remaining, count=1)
            if len(matches) == 4:
                break
    return matches


def _scent_category(label: str) -> str:
    text = label.casefold()
    if any(term in text for term in ("fruit", "berry", "citrus", "apple", "peach", "mango")):
        return "Fruity"
    if any(term in text for term in ("wood", "earth", "smoke", "forest", "cedar")):
        return "Woody"
    if any(term in text for term in ("flower", "floral", "rose", "jasmine", "lavender")):
        return "Floral"
    if any(term in text for term in ("spice", "roast", "coffee", "chocolate")):
        return "Spiced"
    return "Everyday scent"


@app.post("/resolve")
def resolve_scent(request: ResolveRequest) -> dict:
    query = request.query.strip()
    molecule = strip_stereo_mol(query)
    if molecule is not None:
        canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=False)
        return {"mode": "molecule", "query": query, "title": canonical, "subtitle": "Direct SMILES structure", "ingredients": [{"name": canonical, "smiles": canonical, "role": "Entered molecule", "note": "Direct SMILES structure", "proportion": 1.0}]}
    normalized = _name_query_key(query)
    named_molecule = _MOLECULE_NAME_LIBRARY.get(normalized)
    if named_molecule is None and normalized.startswith("d "):
        named_molecule = _MOLECULE_NAME_LIBRARY.get(normalized[2:])
    if named_molecule is None and "δ" in normalized:
        named_molecule = _MOLECULE_NAME_LIBRARY.get(normalized.replace("δ", "delta"))
    if named_molecule is not None:
        name, smiles, note = named_molecule
        return {"mode": "everyday", "query": query, "title": name, "tagline": note,
                "ingredients": _ingredient_payload([(name, smiles, note)])}
    normalized_text = _normalize_scent_text(query)
    match = _SCENT_ALIASES.get(normalized_text)
    if match is None:
        match = next((key for key in sorted(_AROMA_LIBRARY, key=len, reverse=True)
                      if _normalize_scent_text(key) == normalized_text), None)
    if match is None:
        components = _compose_catalog_matches(normalized_text)
        if components:
            ingredient_groups: list[list[tuple[str, str, str]]] = []
            titles: list[str] = []
            for component in components:
                title, _tagline, entries = _AROMA_LIBRARY[component]
                titles.append(title)
                ingredient_groups.append(entries)
            ingredients: list[tuple[str, str, str]] = []
            for ingredient_index in range(max(map(len, ingredient_groups), default=0)):
                for group in ingredient_groups:
                    if ingredient_index < len(group):
                        entry = group[ingredient_index]
                        if all(existing[1] != entry[1] for existing in ingredients):
                            ingredients.append(entry)
                        if len(ingredients) == 4:
                            break
                if len(ingredients) == 4:
                    break
            return {"mode": "everyday", "query": query, "title": " + ".join(titles),
                    "tagline": "A compositional scent accord assembled from curated aroma molecules.",
                    "ingredients": _ingredient_payload(ingredients[:4])}
    if match:
        title, tagline, ingredients = _AROMA_LIBRARY[match]
        return {"mode": "everyday", "query": query, "title": title, "tagline": tagline, "ingredients": _ingredient_payload(ingredients)}
    catalog_keys = list(_AROMA_LIBRARY) + list(_SCENT_ALIASES)
    close_catalog = get_close_matches(normalized_text, [_normalize_scent_text(key) for key in catalog_keys], n=1, cutoff=0.72)
    if close_catalog:
        candidate = next((key for key in catalog_keys if _normalize_scent_text(key) == close_catalog[0]), None)
        canonical = _SCENT_ALIASES.get(candidate, candidate) if candidate else None
        if canonical in _AROMA_LIBRARY:
            title, tagline, ingredients = _AROMA_LIBRARY[canonical]
            return {"mode": "everyday", "query": query, "title": title, "tagline": tagline,
                    "ingredients": _ingredient_payload(ingredients)}
    frame = _dataset_frame()
    labels_path = _artifact_paths()["dataset_dir"] / "labels.json"
    if frame is not None and labels_path.is_file():
        try:
            labels = json.loads(labels_path.read_text(encoding="utf-8"))
            normalized_labels = {_normalize_scent_text(label): label for label in labels}
            descriptor = next((label for label in labels
                               if _normalize_scent_text(label) == normalized_text
                               or _normalize_scent_text(label) in normalized_text
                               or normalized_text in _normalize_scent_text(label)), None)
            if descriptor is None:
                close_descriptor = get_close_matches(normalized_text, list(normalized_labels), n=1, cutoff=0.72)
                descriptor = normalized_labels.get(close_descriptor[0]) if close_descriptor else None
            if descriptor and descriptor in frame.columns:
                candidates = frame.loc[frame[descriptor] > 0, ["smiles", "inchikey"]].head(3)
                ingredients = []
                for _index, row in candidates.iterrows():
                    ingredients.append({"name": f"{descriptor.title()} reference {len(ingredients) + 1}", "smiles": str(row.smiles), "role": "Curated descriptor match", "note": "OpenPOM curated annotation", "proportion": 1 / max(1, len(candidates))})
                if ingredients:
                    return {"mode": "everyday", "query": query, "title": descriptor.title(), "tagline": f"Real reference molecules annotated as {descriptor}.", "ingredients": ingredients}
        except (OSError, ValueError, TypeError):
            pass
    raise HTTPException(status_code=404, detail=f"No scent match for '{query}'. Try a molecule SMILES or one of the scent examples.")


@app.get("/resolve/suggestions")
def resolve_suggestions(q: str = Query(default="", max_length=120)) -> list[dict[str, str]]:
    normalized = _normalize_scent_text(q)
    if len(normalized) < 2:
        return []
    candidates: dict[str, tuple[str, str]] = {}
    for key in _AROMA_LIBRARY:
        candidates[key] = (key, _AROMA_LIBRARY[key][1])
    for alias, target in _SCENT_ALIASES.items():
        candidates[alias] = (target, _AROMA_LIBRARY.get(target, ("", "Curated aroma molecule match.", []))[1])
    for alias, (name, _smiles, note) in _MOLECULE_NAME_LIBRARY.items():
        candidates[alias] = (alias, note or name)
    matched = [key for key in candidates if normalized in _normalize_scent_text(key)]
    if len(matched) < 8:
        normalized_keys = {_normalize_scent_text(key): key for key in candidates}
        fuzzy = get_close_matches(normalized, list(normalized_keys), n=8, cutoff=0.72)
        matched.extend(normalized_keys[key] for key in fuzzy if normalized_keys[key] not in matched)
    results = []
    for key in sorted(set(matched), key=lambda value: (not _normalize_scent_text(value).startswith(normalized), len(value), value))[:8]:
        target, hint = candidates[key]
        label = key.title()
        if target in _AROMA_LIBRARY:
            label = _AROMA_LIBRARY[target][0] if key == target else key.title()
        results.append({"label": label, "category": _scent_category(label), "hint": hint})
    return results


@app.get("/benchmarks")
def benchmarks() -> dict:
    reports = Path("artifacts/reports")
    try:
        return {"benchmarks": json.loads((reports / "benchmarks.json").read_text(encoding="utf-8")),
                "transfer_tasks": json.loads((reports / "transfer_tasks.json").read_text(encoding="utf-8"))}
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise HTTPException(status_code=503, detail=f"Verified benchmark reports are unavailable: {error}") from error


@app.get("/structure")
def structure(smiles: Annotated[str, Query(min_length=1, max_length=2000)], format: str = Query(default="png")) -> Response:
    """Render a 2-D RDKit structure without requiring model artifacts."""
    mol = strip_stereo_mol(smiles)
    if mol is None:
        raise HTTPException(status_code=422, detail="Invalid SMILES; RDKit could not parse the molecule.")
    try:
        from rdkit.Chem import Draw, rdDepictor
        rdDepictor.Compute2DCoords(mol)
        requested_format = format if isinstance(format, str) else "png"
        if requested_format.lower() == "svg":
            from rdkit.Chem.Draw import rdMolDraw2D
            drawer = rdMolDraw2D.MolDraw2DSVG(760, 480)
            options = drawer.drawOptions()
            options.clearBackground = False
            options.bondLineWidth = 2.2
            try:
                options.setSymbolColour((0.87, 0.91, 0.97))
            except AttributeError:
                pass
            palette = {"O": (1.0, 0.40, 0.48), "N": (0.35, 0.72, 1.0), "S": (1.0, 0.74, 0.18), "F": (0.35, 0.95, 0.72), "Cl": (0.35, 0.95, 0.72), "Br": (0.35, 0.95, 0.72), "I": (0.35, 0.95, 0.72)}
            highlight_atoms = [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetSymbol() in palette]
            highlight_colors = {atom.GetIdx(): palette[atom.GetSymbol()] for atom in mol.GetAtoms() if atom.GetSymbol() in palette}
            drawer.DrawMolecule(mol, highlightAtoms=highlight_atoms, highlightAtomColors=highlight_colors)
            drawer.FinishDrawing()
            return Response(content=drawer.GetDrawingText(), media_type="image/svg+xml", headers={"Cache-Control": "no-store"})
        image = Draw.MolToImage(mol, size=(520, 340), kekulize=True)
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        return Response(content=buffer.getvalue(), media_type="image/png", headers={"Cache-Control": "no-store"})
    except Exception as error:
        raise HTTPException(status_code=422, detail=f"Could not render molecular structure: {error}") from error


@app.post("/conformer")
def conformer(request: ConformerRequest) -> dict:
    mol = strip_stereo_mol(request.smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise HTTPException(status_code=422, detail="Invalid SMILES; RDKit could not parse the molecule.")
    try:
        from rdkit.Chem import AllChem, Descriptors, Lipinski, rdMolDescriptors
        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        mol = Chem.AddHs(mol)
        embed_params = AllChem.ETKDGv3()
        embed_params.randomSeed = 17
        embedded = AllChem.EmbedMolecule(mol, embed_params)
        if embedded >= 0:
            try:
                AllChem.MMFFOptimizeMolecule(mol, maxIters=40)
            except Exception:
                pass
        else:
            AllChem.Compute2DCoords(mol)
        conf = mol.GetConformer()
        coordinates = [conf.GetAtomPosition(atom.GetIdx()) for atom in mol.GetAtoms()]
        center = tuple(sum(float(point[axis]) for point in coordinates) / len(coordinates) for axis in range(3))
        radius = max((sum((float(point[axis]) - center[axis]) ** 2 for axis in range(3)) ** 0.5 for point in coordinates), default=1.0) or 1.0
        atoms = []
        for atom in mol.GetAtoms():
            point = conf.GetAtomPosition(atom.GetIdx())
            atoms.append({"id": atom.GetIdx(), "element": atom.GetSymbol(), "x": (float(point.x) - center[0]) * 3.0 / radius, "y": (float(point.y) - center[1]) * 3.0 / radius, "z": (float(point.z) - center[2]) * 3.0 / radius, "formal_charge": atom.GetFormalCharge(), "aromatic": atom.GetIsAromatic()})
        bonds = [{"from": bond.GetBeginAtomIdx(), "to": bond.GetEndAtomIdx(), "order": float(bond.GetBondTypeAsDouble()), "aromatic": bond.GetIsAromatic()} for bond in mol.GetBonds()]
        return {"canonical_smiles": canonical, "atoms": atoms, "bonds": bonds, "formula": rdMolDescriptors.CalcMolFormula(mol), "molecular_weight": float(Descriptors.MolWt(mol)), "heavy_atom_count": mol.GetNumHeavyAtoms(), "rotatable_bonds": int(Lipinski.NumRotatableBonds(mol)), "tpsa": float(rdMolDescriptors.CalcTPSA(mol)), "logp": float(Descriptors.MolLogP(mol))}
    except Exception as error:
        raise HTTPException(status_code=422, detail=f"Could not generate a molecular conformer: {error}") from error


def _sanitize_mutation(mol) -> str | None:
    from rdkit import Chem
    try:
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    except Exception:
        return None


@app.post("/mutate")
def mutate(request: MutationRequest) -> dict:
    mol = strip_stereo_mol(request.smiles)
    if mol is None:
        raise HTTPException(status_code=422, detail="Invalid SMILES; RDKit could not parse the molecule.")
    original = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    operation = request.operation
    labels = {"swap_o_to_s": ("Sulfur Swap", "oxygen replaced by sulfur"), "extend_chain": ("Chain Extension", "one carbon added"), "strip_methyl": ("Methyl Trim", "terminal methyl removed"), "add_hydroxyl": ("Hydroxylation", "hydroxyl group attached"), "esterify_or_acetylate": ("Esterification", "acetyl ester group added"), "add_ring_or_aromatize": ("Ring / Aromaticity", "phenyl motif introduced")}
    if operation == "wildcard":
        wildcard = "CC(=O)OC1=CC=CC=C1C(=O)O"
        return {"ok": True, "mutated_smiles": wildcard, "original_smiles": original, "operation": operation, "label": "Wildcard vial", "change_summary": "A verified aromatic ester analog with a bright, balsamic twist."}
    try:
        rw = Chem.RWMol(mol)
        changed = False
        if operation == "swap_o_to_s":
            for atom in rw.GetAtoms():
                if atom.GetSymbol() == "O":
                    atom.SetAtomicNum(16)
                    changed = True
                    break
        elif operation == "extend_chain":
            carbon = next((a for a in rw.GetAtoms() if a.GetSymbol() == "C" and a.GetDegree() == 1 and not a.GetIsAromatic()), None)
            if carbon is not None:
                new = rw.AddAtom(Chem.Atom("C"))
                rw.AddBond(carbon.GetIdx(), new, Chem.BondType.SINGLE)
                changed = True
        elif operation == "strip_methyl":
            terminal = next((a for a in rw.GetAtoms() if a.GetSymbol() == "C" and a.GetDegree() == 1 and not a.GetIsAromatic()), None)
            if terminal is not None:
                rw.RemoveAtom(terminal.GetIdx())
                changed = True
        elif operation == "add_hydroxyl":
            carbon = next((a for a in rw.GetAtoms() if a.GetSymbol() == "C" and a.GetTotalNumHs() > 0), None)
            if carbon is not None:
                oxygen = rw.AddAtom(Chem.Atom("O"))
                rw.AddBond(carbon.GetIdx(), oxygen, Chem.BondType.SINGLE)
                changed = True
        elif operation == "esterify_or_acetylate":
            from rdkit.Chem import rdChemReactions
            reaction = rdChemReactions.ReactionFromSmarts("[O;H1:1]>>[O:1]C(=O)C")
            products = reaction.RunReactants((mol,)) if reaction else []
            if products:
                rw = Chem.RWMol(products[0][0])
                changed = True
        elif operation == "add_ring_or_aromatize":
            from rdkit.Chem import rdChemReactions
            reaction = rdChemReactions.ReactionFromSmarts("[C:1]>>[C:1]c1ccccc1")
            products = reaction.RunReactants((mol,)) if reaction else []
            if products:
                rw = Chem.RWMol(products[0][0])
                changed = True
        else:
            return {"ok": False, "mutated_smiles": None, "original_smiles": original, "operation": operation, "label": "Unknown operation", "change_summary": "Choose one of the available alchemy operations."}
        mutated = _sanitize_mutation(rw) if changed else None
        if not mutated or mutated == original:
            return {"ok": False, "mutated_smiles": None, "original_smiles": original, "operation": operation, "label": labels.get(operation, (operation, ""))[0], "change_summary": "This molecule has no compatible open site for that transformation."}
        label, summary = labels[operation]
        return {"ok": True, "mutated_smiles": mutated, "original_smiles": original, "operation": operation, "label": label, "change_summary": summary + "; structure sanitized by RDKit."}
    except Exception as error:
        return {"ok": False, "mutated_smiles": None, "original_smiles": original, "operation": operation, "label": "Mutation unavailable", "change_summary": f"RDKit could not apply this transformation: {error}"}


@app.get("/map")
def map_points(limit: Annotated[int, Query(ge=1, le=5000)] = 4983) -> dict:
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
             "smiles": str(smiles_values[i]), "inchikey": str(inchikeys[i]), **_semantic_fields(str(inchikeys[i]))}
            for i in range(len(coordinates))
        ]
        return {"status": "ready", "coordinate_scope": metadata.get("coordinate_scope"),
                "projection_dim": metadata.get("projection_dim"), "points": points,
                "n_points_returned": len(points), "n_points_total": int(metadata.get("n_molecules", len(points)))}
    except (OSError, ValueError, KeyError) as error:
        raise HTTPException(status_code=503, detail=f"Reference map index is incompatible: {error}") from error
