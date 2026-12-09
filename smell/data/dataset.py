"""Dataset loading and safe tensor-only graph caching.

The cache uses NPZ arrays with ``allow_pickle=False`` plus a JSON manifest.
Never deserialize arbitrary PyTorch/Pickle cache files from untrusted sources.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from smell.data.featurize import (
    ATOM_DIM,
    BOND_DIM,
    FEATURE_SCHEMA_VERSION,
    GLOBAL_DIM,
    STANDARDISATION_VERSION,
    canonical_smiles,
    mol_to_data,
)

CACHE_SCHEMA_VERSION = "olfactomap-npz-graph-cache-v2"


def dataset_fingerprint(df: pd.DataFrame, labels: list[str], preprocessing: dict | None = None) -> str:
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("Fingerprint labels must be a non-empty ordered unique list.")
    missing = [column for column in ["smiles", *labels] if column not in df.columns]
    if missing:
        raise ValueError(f"Cannot fingerprint missing columns: {missing}")
    canonical_values = [canonical_smiles(value) for value in df["smiles"].astype(str).tolist()]
    if any(value is None for value in canonical_values):
        raise ValueError("Cannot fingerprint a dataset containing invalid SMILES.")
    targets = df[labels].to_numpy(dtype=np.float32, copy=True)
    payload = {
        "canonical_smiles": canonical_values,
        "labels": labels,
        "targets_sha256": hashlib.sha256(targets.tobytes(order="C")).hexdigest(),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "standardisation_version": STANDARDISATION_VERSION,
        "preprocessing": preprocessing or {},
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def load_table(data_dir: str | Path) -> tuple[pd.DataFrame, list[str]]:
    root = Path(data_dir)
    table_path = root / "dataset.parquet"
    labels_path = root / "labels.json"
    if not table_path.is_file() or not labels_path.is_file():
        raise FileNotFoundError(f"Expected dataset.parquet and labels.json under {root}")
    df = pd.read_parquet(table_path)
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("labels.json must contain a non-empty, unique ordered label list.")
    missing = sorted(set(labels) - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing labels: {missing}")
    if "smiles" not in df.columns or "inchikey" not in df.columns:
        raise ValueError("Dataset requires smiles and inchikey columns.")
    if not df["inchikey"].is_unique:
        raise ValueError("Processed dataset contains duplicate InChIKeys; rebuild after deduplication.")
    targets = df[labels].to_numpy(dtype=np.float32)
    if not np.isfinite(targets).all() or not np.isin(targets, [0.0, 1.0]).all():
        raise ValueError("Processed dataset odor labels must be finite binary 0/1 values.")
    return df, labels


def build_graphs(df: pd.DataFrame, labels: list[str]) -> list[Data]:
    targets = df[labels].to_numpy(dtype=np.float32)
    graphs: list[Data] = []
    smiles_values = df["smiles"].astype(str).tolist()
    for position, (smiles, target) in enumerate(zip(smiles_values, targets, strict=True)):
        graph = mol_to_data(smiles, target)
        if graph is None:
            raise ValueError(f"Invalid canonical SMILES at positional row {position}: {smiles}")
        graph.row_index = torch.tensor([position], dtype=torch.long)
        graphs.append(graph)
    return graphs


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save_tensor_cache(graphs: list[Data], path: Path, fingerprint: str, labels: list[str]) -> None:
    x_parts, edge_index_parts, edge_attr_parts = [], [], []
    graph_ptr = [0]
    edge_ptr = [0]
    u_rows, y_rows, smiles = [], [], []
    node_offset = 0
    for graph in graphs:
        x_parts.append(graph.x.cpu().numpy())
        edge_index_parts.append(graph.edge_index.cpu().numpy() + node_offset)
        edge_attr_parts.append(graph.edge_attr.cpu().numpy())
        node_offset += graph.x.shape[0]
        graph_ptr.append(node_offset)
        edge_ptr.append(edge_ptr[-1] + graph.edge_index.shape[1])
        u_rows.append(graph.u.cpu().numpy().reshape(1, -1))
        y_rows.append(graph.y.cpu().numpy().reshape(1, -1))
        smiles.append(str(graph.smiles))
    arrays = {
        "x": np.concatenate(x_parts, axis=0).astype(np.float32),
        "edge_index": np.concatenate(edge_index_parts, axis=1).astype(np.int64),
        "edge_attr": np.concatenate(edge_attr_parts, axis=0).astype(np.float32),
        "graph_ptr": np.asarray(graph_ptr, dtype=np.int64),
        "edge_ptr": np.asarray(edge_ptr, dtype=np.int64),
        "u": np.concatenate(u_rows, axis=0).astype(np.float32),
        "y": np.concatenate(y_rows, axis=0).astype(np.float32),
        "smiles": np.asarray(smiles, dtype="U"),
    }
    np.savez_compressed(path, **arrays)
    manifest = {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "dataset_fingerprint": fingerprint,
        "labels": labels,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "standardisation_version": STANDARDISATION_VERSION,
        "graph_count": len(graphs),
        "cache_sha256": _sha256(path),
        "trusted_local_only": False,
        "serialization": "numpy-npz-allow_pickle-false",
    }
    path.with_suffix(".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _load_tensor_cache(path: Path, fingerprint: str, labels: list[str]) -> list[Data]:
    manifest_path = path.with_suffix(".json")
    if not manifest_path.is_file():
        raise ValueError(f"Cache manifest missing for {path}; refusing unsafe or incompatible cache.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = (CACHE_SCHEMA_VERSION, fingerprint, labels, FEATURE_SCHEMA_VERSION, STANDARDISATION_VERSION)
    actual = (
        manifest.get("cache_schema_version"), manifest.get("dataset_fingerprint"), manifest.get("labels"),
        manifest.get("feature_schema_version"), manifest.get("standardisation_version"),
    )
    if actual != expected:
        raise ValueError(f"Incompatible graph cache manifest at {manifest_path}; remove and rebuild it.")
    if manifest.get("cache_sha256") != _sha256(path):
        raise ValueError(f"Graph cache SHA-256 mismatch for {path}; remove and rebuild it.")
    with np.load(path, allow_pickle=False) as cache:
        x = cache["x"]
        edge_index = cache["edge_index"]
        edge_attr = cache["edge_attr"]
        graph_ptr, edge_ptr = cache["graph_ptr"], cache["edge_ptr"]
        u, y, smiles = cache["u"], cache["y"], cache["smiles"]
        graph_count = len(smiles)
        if graph_ptr.shape != (graph_count + 1,) or edge_ptr.shape != (graph_count + 1,):
            raise ValueError("Graph cache pointer arrays have incompatible lengths.")
        if graph_ptr[0] != 0 or graph_ptr[-1] != len(x) or edge_ptr[0] != 0 or edge_ptr[-1] != edge_index.shape[1]:
            raise ValueError("Graph cache pointer arrays do not span their tensor arrays.")
        if x.ndim != 2 or x.shape[1] != ATOM_DIM or edge_attr.ndim != 2 or edge_attr.shape[1] != BOND_DIM:
            raise ValueError("Graph cache feature dimensions do not match the active schema.")
        if edge_index.shape != (2, len(edge_attr)) or u.shape != (graph_count, GLOBAL_DIM):
            raise ValueError("Graph cache edge/global feature shapes are incompatible.")
        if y.shape != (graph_count, len(labels)):
            raise ValueError("Graph cache target shape does not match the requested label count.")
        if np.any(np.diff(graph_ptr) <= 0) or np.any(np.diff(edge_ptr) < 0):
            raise ValueError("Graph cache pointers are not monotonic or contain empty graphs.")
        if not all(np.isfinite(array).all() for array in (x, edge_attr, u, y)):
            raise ValueError("Graph cache contains non-finite numeric values.")
        graphs = []
        for index in range(len(graph_ptr) - 1):
            n0, n1 = int(graph_ptr[index]), int(graph_ptr[index + 1])
            e0, e1 = int(edge_ptr[index]), int(edge_ptr[index + 1])
            local_edges = edge_index[:, e0:e1] - n0
            if local_edges.size and (local_edges.min() < 0 or local_edges.max() >= (n1 - n0)):
                raise ValueError(f"Graph cache edge index is out of bounds for graph {index}.")
            graphs.append(Data(
                x=torch.from_numpy(x[n0:n1].copy()),
                edge_index=torch.from_numpy(local_edges.copy()),
                edge_attr=torch.from_numpy(edge_attr[e0:e1].copy()),
                u=torch.from_numpy(u[index:index + 1].copy()),
                y=torch.from_numpy(y[index:index + 1].copy()),
                smiles=str(smiles[index]),
                row_index=torch.tensor([index], dtype=torch.long),
            ))
    return graphs


def load_or_cache_graphs(
    df: pd.DataFrame,
    labels: list[str],
    cache_dir: str | Path,
    cache_name: str = "graphs",
    preprocessing: dict | None = None,
) -> list[Data]:
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    fingerprint = dataset_fingerprint(df, labels, preprocessing)
    path = root / f"{cache_name}_{fingerprint[:20]}.npz"
    if path.exists():
        return _load_tensor_cache(path, fingerprint, labels)
    graphs = build_graphs(df, labels)
    _save_tensor_cache(graphs, path, fingerprint, labels)
    return graphs
