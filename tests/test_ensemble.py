import copy

import pytest

from smell.predict import validate_ensemble_metadata

BASE = {
    "labels": ["sweet", "floral"],
    "feature_schema_version": "olfactomap-graph-v1",
    "standardisation_version": "rdkit-canonical-no-stereo-v1",
    "preprocessing_version": "rdkit-canonical-no-stereo-v1",
    "projection_dim": 256,
    "split": "random",
    "dataset_manifest_sha256": "d" * 64,
    "model": {"hidden": 192, "projection_dim": 256},
}


def test_compatible_ensemble_metadata():
    validate_ensemble_metadata([BASE, copy.deepcopy(BASE)])


@pytest.mark.parametrize("field", ["labels", "split", "dataset_manifest_sha256", "feature_schema_version", "standardisation_version", "preprocessing_version", "projection_dim", "model"])
def test_incompatible_ensemble_metadata_rejected(field):
    other = copy.deepcopy(BASE)
    other[field] = ["different"] if field == "labels" else "different"
    with pytest.raises(ValueError, match=field):
        validate_ensemble_metadata([BASE, other])
