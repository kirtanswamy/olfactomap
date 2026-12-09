import numpy as np
import pandas as pd
import pytest

from smell.data.dataset import (
    _load_tensor_cache,
    dataset_fingerprint,
    load_or_cache_graphs,
)


def test_fingerprint_covers_targets_label_order_and_preprocessing():
    frame = pd.DataFrame({"smiles": ["CCO", "c1ccccc1"], "sweet": [1, 0], "floral": [0, 1]})
    base = dataset_fingerprint(frame, ["sweet", "floral"], {"split": "train"})
    changed_target = frame.copy()
    changed_target.loc[0, "sweet"] = 0
    assert dataset_fingerprint(changed_target, ["sweet", "floral"], {"split": "train"}) != base
    assert dataset_fingerprint(frame, ["floral", "sweet"], {"split": "train"}) != base
    assert dataset_fingerprint(frame, ["sweet", "floral"], {"split": "validation"}) != base


def test_npz_graph_cache_round_trip_and_manifest_hash(tmp_path):
    frame = pd.DataFrame({"smiles": ["CCO", "c1ccccc1"], "sweet": [1, 0], "floral": [0, 1]})
    first = load_or_cache_graphs(frame, ["sweet", "floral"], tmp_path, "fixture")
    cache = next(tmp_path.glob("fixture_*.npz"))
    second = _load_tensor_cache(cache, dataset_fingerprint(frame, ["sweet", "floral"]), ["sweet", "floral"])
    assert len(first) == len(second) == 2
    assert np.array_equal(first[0].x.numpy(), second[0].x.numpy())
    manifest = cache.with_suffix(".json")
    manifest.write_text(manifest.read_text().replace('"cache_sha256": "', '"cache_sha256": "0'), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        _load_tensor_cache(cache, dataset_fingerprint(frame, ["sweet", "floral"]), ["sweet", "floral"])
