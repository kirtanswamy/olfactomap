import numpy as np
import pytest

from smell.calibrate import PerLabelPlattCalibrator


def test_calibration_save_load_round_trip(tmp_path):
    rng = np.random.default_rng(4)
    logits = rng.normal(size=(80, 3))
    targets = (logits + rng.normal(scale=0.8, size=logits.shape) > 0).astype(np.int8)
    metadata = {
        "checkpoint_sha256": "a" * 64, "split": "random", "fold": 0,
        "feature_schema_version": "olfactomap-graph-v1",
        "standardisation_version": "rdkit-canonical-no-stereo-v1",
        "fitting_source": "validation_fold_logits",
    }
    fitted = PerLabelPlattCalibrator().fit(logits, targets, ["a", "b", "c"], metadata)
    before = fitted.predict_proba(logits, ["a", "b", "c"])
    path = tmp_path / "calibration.json"
    fitted.save(path)
    loaded = PerLabelPlattCalibrator.load(path, ["a", "b", "c"], {"checkpoint_sha256": "a" * 64})
    after = loaded.predict_proba(logits, ["a", "b", "c"])
    assert np.allclose(before, after)
    assert loaded.metadata["fitting_source"] == "validation_fold_logits"


def test_calibration_rejects_incompatible_labels(tmp_path):
    calibrator = PerLabelPlattCalibrator().fit(
        np.array([[-1.0], [1.0]]), np.array([[0], [1]]), ["sweet"],
        {"checkpoint_sha256": "hash", "fitting_source": "validation_fold_logits"},
    )
    path = tmp_path / "calibration.json"
    calibrator.save(path)
    with pytest.raises(ValueError, match="label order"):
        PerLabelPlattCalibrator.load(path, expected_labels=["floral"])


def test_calibration_rejects_non_validation_fit_source():
    with pytest.raises(ValueError, match="validation_fold_logits"):
        PerLabelPlattCalibrator().fit(
            np.array([[0.0], [1.0]]), np.array([[0], [1]]), ["sweet"],
            {"fitting_source": "training_logits"},
        )


def test_single_class_validation_label_remains_explicitly_uncalibrated():
    logits = np.array([[-2.0, -1.0], [-1.0, -0.5], [1.0, -0.2], [2.0, 0.2]])
    targets = np.array([[0, 0], [0, 0], [1, 0], [1, 0]], dtype=np.int8)
    calibrator = PerLabelPlattCalibrator().fit(
        logits, targets, ["sweet", "floral"], {"fitting_source": "validation_fold_logits"}
    )
    assert calibrator.calibrated_label_mask().tolist() == [True, False]
    probabilities = calibrator.predict_proba(logits, ["sweet", "floral"])
    raw_sigmoid = 1.0 / (1.0 + np.exp(-logits))
    assert np.allclose(probabilities[:, 1], raw_sigmoid[:, 1])
    assert calibrator.metadata["uncalibrated_labels"] == ["floral"]
