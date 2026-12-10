"""Build the canonical OpenPOM/fixture multi-label table and deterministic folds."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from smell.data.featurize import (
    FEATURE_SCHEMA_VERSION,
    STANDARDISATION_VERSION,
    canonical_smiles,
    inchi_key,
)


def mol_scaffold(smiles: str, key: str | None = None) -> str:
    """Return a Murcko scaffold; acyclic compounds get molecule-specific groups."""
    standard = canonical_smiles(smiles)
    mol = Chem.MolFromSmiles(standard) if standard else None
    if mol is None:
        raise ValueError(f"Invalid SMILES while computing scaffold: {smiles}")
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    if scaffold:
        return scaffold
    fallback_key = key or inchi_key(smiles)
    if not fallback_key:
        raise ValueError(f"Unable to form deterministic acyclic fallback key for {smiles}")
    return f"ACYCLIC::{fallback_key}"


def make_iterative_folds(y: np.ndarray, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """Assign rows with iterative-stratification's multilabel K-fold algorithm."""
    if y.ndim != 2 or y.shape[0] < n_folds or y.shape[1] < 1:
        raise ValueError("y must be a non-empty 2-D matrix with at least n_folds rows.")
    if n_folds < 2:
        raise ValueError("n_folds must be at least two.")
    try:
        from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
    except ImportError as error:
        raise RuntimeError(
            "iterative-stratification is required; install the Python 3.11 project dependencies."
        ) from error
    folds = np.full(y.shape[0], -1, dtype=np.int16)
    if y.shape[1] == 1:
        from sklearn.model_selection import KFold, StratifiedKFold

        col = y[:, 0].astype(int)
        counts = np.bincount(col)
        if len(counts) == 2 and counts.min() >= n_folds:
            splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
            split_iter = splitter.split(np.zeros((len(y), 1)), col)
        else:
            splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
            split_iter = splitter.split(np.zeros((len(y), 1)))
    else:
        splitter = MultilabelStratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        split_iter = splitter.split(np.zeros((len(y), 1)), y)
    for fold, (_, held_out) in enumerate(split_iter):
        folds[held_out] = fold
    if (folds < 0).any() or set(folds.tolist()) != set(range(n_folds)):
        raise RuntimeError("Iterative stratification did not assign every row to every fold.")
    return folds


def make_scaffold_folds(
    smiles: list[str], n_folds: int = 5, seed: int = 0, inchikeys: list[str] | None = None,
    targets: np.ndarray | None = None,
) -> np.ndarray:
    """Greedily balance scaffold groups while keeping every group in one fold."""
    if n_folds < 2 or len(smiles) < n_folds:
        raise ValueError("Need at least n_folds molecules and n_folds >= 2.")
    keys = inchikeys or [inchi_key(value) or f"INVALID::{i}" for i, value in enumerate(smiles)]
    if len(keys) != len(smiles):
        raise ValueError("inchikeys and smiles lengths differ.")
    groups: dict[str, list[int]] = {}
    for index, (value, key) in enumerate(zip(smiles, keys, strict=True)):
        groups.setdefault(mol_scaffold(value, key), []).append(index)
    n_labels = targets.shape[1] if targets is not None else 0
    y = np.asarray(targets, dtype=np.float64) if targets is not None else np.zeros((len(smiles), 0))
    if y.shape[0] != len(smiles):
        raise ValueError("targets row count does not match molecules.")
    rng = np.random.default_rng(seed)
    tie_order = {name: float(rng.random()) for name in groups}
    total_pos = np.maximum(y.sum(axis=0), 1.0) if n_labels else np.ones(0)
    group_rows = []
    for name, indices in groups.items():
        group_y = y[indices].sum(axis=0) if n_labels else np.zeros(0)
        rarity = float((group_y / total_pos).sum()) if n_labels else 0.0
        group_rows.append((name, indices, group_y, rarity))
    group_rows.sort(key=lambda item: (-item[3], -len(item[1]), tie_order[item[0]], item[0]))
    fold_sizes = np.zeros(n_folds, dtype=np.float64)
    fold_pos = np.zeros((n_folds, n_labels), dtype=np.float64)
    target_size = len(smiles) / n_folds
    target_pos = y.sum(axis=0) / n_folds if n_labels else np.zeros(0)
    assignment: dict[str, int] = {}
    for name, indices, group_y, _ in group_rows:
        scores = []
        for fold in range(n_folds):
            size_denom = max(target_size, 1.0)
            size_before = ((fold_sizes[fold] - target_size) / size_denom) ** 2
            size_after = ((fold_sizes[fold] + len(indices) - target_size) / size_denom) ** 2
            size_delta = size_after - size_before
            if n_labels:
                pos_denom = np.maximum(target_pos, 1.0)
                label_before = float(np.mean(((fold_pos[fold] - target_pos) / pos_denom) ** 2))
                label_after = float(np.mean(((fold_pos[fold] + group_y - target_pos) / pos_denom) ** 2))
                label_delta = label_after - label_before
            else:
                label_delta = 0.0
            scores.append((label_delta + 0.25 * size_delta, fold_sizes[fold], fold))
        chosen = min(scores)[2]
        assignment[name] = chosen
        fold_sizes[chosen] += len(indices)
        if n_labels:
            fold_pos[chosen] += group_y
    folds = np.asarray([assignment[mol_scaffold(s, k)] for s, k in zip(smiles, keys, strict=True)], dtype=np.int16)
    if len(set(folds.tolist())) != n_folds:
        raise ValueError("Scaffold grouping produced an empty fold; reduce n_folds or inspect group sizes.")
    return folds


def _infer_source_columns(frame: pd.DataFrame, smiles_col: str | None, labels: list[str] | None) -> tuple[str, list[str]]:
    if smiles_col is None:
        smiles_col = "nonStereoSMILES" if "nonStereoSMILES" in frame.columns else "smiles"
    if smiles_col not in frame.columns:
        raise ValueError(
            f"No molecular column found. Expected 'nonStereoSMILES' or 'smiles'; columns={list(frame.columns[:12])}"
        )
    if labels is not None:
        missing = sorted(set(labels) - set(frame.columns))
        if missing:
            raise ValueError(f"Requested labels not present in source CSV: {missing}")
        return smiles_col, labels
    excluded = {smiles_col, "smiles", "descriptors", "inchikey"}
    candidate_labels = []
    for column in frame.columns:
        if column in excluded:
            continue
        numeric = pd.to_numeric(frame[column], errors="coerce")
        values = set(numeric.dropna().unique().tolist())
        if len(values) and values.issubset({0, 1}):
            candidate_labels.append(column)
    if not candidate_labels:
        raise ValueError("No binary odor-label columns found in source CSV.")
    return smiles_col, candidate_labels


def build_dataset(
    csv_path: str | Path,
    out_dir: str | Path,
    smiles_col: str | None = None,
    min_positives: int = 20,
    n_folds: int = 5,
    seed: int = 0,
    seeds: list[int] | None = None,
    labels: list[str] | None = None,
    source_url: str | None = None,
    source_sha256: str | None = None,
) -> pd.DataFrame:
    if min_positives < 1:
        raise ValueError("min_positives must be at least one.")
    if n_folds < 2:
        raise ValueError("n_folds must be at least two.")
    path = Path(csv_path)
    raw_bytes = path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    download_manifest_path = path.parent / "download_manifest.json"
    download_manifest = None
    if download_manifest_path.is_file():
        candidate = json.loads(download_manifest_path.read_text(encoding="utf-8"))
        if candidate.get("file") == path.name:
            if candidate.get("sha256") != digest:
                raise ValueError("Local OpenPOM download manifest SHA-256 does not match the CSV payload.")
            download_manifest = candidate
    if source_sha256 and digest.lower() != source_sha256.lower():
        raise ValueError(f"Source SHA-256 mismatch: expected {source_sha256}, got {digest}")
    source = pd.read_csv(path)
    smiles_col, label_columns = _infer_source_columns(source, smiles_col, labels)
    numeric = source[label_columns].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any() or not numeric.isin([0, 1]).all().all():
        raise ValueError("Every selected odor label must contain only binary 0/1 values.")
    cleaned_rows: list[dict] = []
    invalid_rows = 0
    for position, smiles_value in enumerate(source[smiles_col].astype(str).tolist()):
        canonical = canonical_smiles(smiles_value)
        key = inchi_key(smiles_value)
        if canonical is None or key is None:
            invalid_rows += 1
            continue
        row = {"smiles": canonical, "inchikey": key}
        row.update({label: int(numeric.iloc[position][label]) for label in label_columns})
        cleaned_rows.append(row)
    if not cleaned_rows:
        raise ValueError("No valid molecules remained after RDKit parsing and canonicalisation.")
    canonical_frame = pd.DataFrame(cleaned_rows)
    before_dedup = len(canonical_frame)
    # InChIKey is the identity key; binary labels are merged with logical OR (max).
    merged = canonical_frame.groupby("inchikey", sort=False, as_index=False).agg(
        {"smiles": "first", **{label: "max" for label in label_columns}}
    )
    duplicate_rows_removed = before_dedup - len(merged)
    supports = merged[label_columns].sum(axis=0)
    selected_labels = [label for label in label_columns if int(supports[label]) >= min_positives]
    if not selected_labels:
        raise ValueError(
            f"No odor labels meet min_positives={min_positives}; supports were {supports.to_dict()}"
        )
    merged = merged[["smiles", "inchikey", *selected_labels]].copy().reset_index(drop=True)
    target_matrix = merged[selected_labels].to_numpy(dtype=np.int8)
    fold_seeds = sorted(set(seeds if seeds is not None else [seed]))
    if not fold_seeds:
        raise ValueError("At least one split seed is required.")
    for fold_seed in fold_seeds:
        merged[f"fold_random_s{fold_seed}"] = make_iterative_folds(target_matrix, n_folds, fold_seed)
        merged[f"fold_scaffold_s{fold_seed}"] = make_scaffold_folds(
            merged["smiles"].tolist(), n_folds, fold_seed,
            merged["inchikey"].tolist(), target_matrix,
        )
    _assert_dataset_splits(merged, selected_labels, n_folds, fold_seeds)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(root / "dataset.parquet", index=False)
    (root / "labels.json").write_text(json.dumps(selected_labels, indent=2), encoding="utf-8")
    (root / "inchikeys.json").write_text(
        json.dumps(merged["inchikey"].astype(str).tolist(), separators=(",", ":")), encoding="utf-8"
    )
    manifest = {
        "dataset_name": "olfactomap-curated-goodscents-leffingwell",
        "source_url": source_url or (download_manifest or {}).get("source_url"),
        "retrieval_date_utc": (download_manifest or {}).get("retrieval_date_utc"),
        "dataset_build_date_utc": datetime.now(UTC).isoformat(),
        "source_sha256": digest,
        "download_manifest_path": str(download_manifest_path) if download_manifest else None,
        "source_file": path.name,
        "source_rows": int(len(source)),
        "retrieval_date_source": (
            "artifacts/raw/download_manifest.json" if download_manifest
            else "not supplied; dataset build date must not be interpreted as retrieval date"
        ),
        "valid_rows_before_deduplication": int(before_dedup),
        "invalid_rows_removed": int(invalid_rows),
        "duplicate_rows_merged_by_inchikey": int(duplicate_rows_removed),
        "processed_molecules": int(len(merged)),
        "available_source_label_columns": int(len(label_columns)),
        "retained_label_count": int(len(selected_labels)),
        "retained_labels": selected_labels,
        "positive_support_by_retained_label": {label: int(merged[label].sum()) for label in selected_labels},
        "processing_parameters": {
            "smiles_column": smiles_col,
            "deduplication_key": "InChIKey after stereo stripping",
            "label_merge": "elementwise maximum (logical OR)",
            "min_positives": min_positives,
            "n_folds": n_folds,
            "seeds": fold_seeds,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "standardisation_version": STANDARDISATION_VERSION,
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return merged


def _assert_dataset_splits(df: pd.DataFrame, labels: list[str], n_folds: int, seeds: list[int]) -> None:
    if not df["inchikey"].is_unique:
        raise AssertionError("InChIKey deduplication invariant failed.")
    for seed in seeds:
        for strategy in ("random", "scaffold"):
            column = f"fold_{strategy}_s{seed}"
            values = set(df[column].tolist())
            if values != set(range(n_folds)):
                raise AssertionError(f"{column} does not contain all folds: {values}")
            if strategy == "scaffold":
                scaffold_to_fold: dict[str, int] = {}
                for row in df[["smiles", "inchikey", column]].itertuples(index=False):
                    scaffold = mol_scaffold(row[0], row[1])
                    prior = scaffold_to_fold.setdefault(scaffold, int(row[2]))
                    if prior != int(row[2]):
                        raise AssertionError(f"Scaffold leakage in {column}: {scaffold}")
    if not labels:
        raise AssertionError("No labels retained.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build OlfactoMap's canonical multi-label odor dataset.")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("artifacts/dataset"))
    parser.add_argument("--smiles-col")
    parser.add_argument("--min-positives", type=int, default=20)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", default="0,1", help="Comma-separated split seeds.")
    parser.add_argument("--source-url")
    parser.add_argument("--source-sha256")
    args = parser.parse_args()
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    result = build_dataset(
        args.csv, args.out, args.smiles_col, args.min_positives, args.folds,
        args.seed, seeds, source_url=args.source_url, source_sha256=args.source_sha256,
    )
    print(json.dumps({"molecules": len(result), "labels": len(json.loads((args.out / "labels.json").read_text()))}, indent=2))


if __name__ == "__main__":
    main()
