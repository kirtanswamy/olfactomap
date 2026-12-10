"""Per-label Platt calibration fitted only on explicitly supplied held-out logits."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

CALIBRATION_SCHEMA_VERSION = "olfactomap-platt-calibration-v1"


class PerLabelPlattCalibrator:
    def __init__(self) -> None:
        self.parameters: list[dict[str, float | None]] = []
        self.labels: list[str] = []
        self.metadata: dict = {}

    def fit(
        self, logits: np.ndarray, targets: np.ndarray, labels: list[str] | None = None,
        metadata: dict | None = None,
    ) -> PerLabelPlattCalibrator:
        logits = np.asarray(logits, dtype=np.float64)
        targets = np.asarray(targets, dtype=np.int8)
        if logits.ndim != 2 or logits.shape != targets.shape or logits.shape[0] < 1:
            raise ValueError("Calibration logits and targets must be non-empty, equal-shaped 2-D arrays.")
        if not np.isfinite(logits).all() or not np.isin(targets, [0, 1]).all():
            raise ValueError("Calibration inputs must be finite logits and binary targets.")
        if labels is None:
            labels = [str(i) for i in range(logits.shape[1])]
        if len(labels) != logits.shape[1] or len(set(labels)) != len(labels):
            raise ValueError("Calibration label order must be unique and match the logit width.")
        self.parameters = []
        uncalibrated_labels = []
        for index, label in enumerate(labels):
            target = targets[:, index]
            if np.unique(target).size < 2:
                # A single-class validation partition cannot identify a Platt slope/intercept.
                # Preserve raw sigmoid scores for this label and mark it explicitly uncalibrated.
                self.parameters.append({
                    "coef": None, "intercept": None, "constant": None, "calibrated": False,
                })
                uncalibrated_labels.append(label)
                continue
            estimator = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
            estimator.fit(logits[:, [index]], target)
            self.parameters.append({
                "coef": float(estimator.coef_[0, 0]),
                "intercept": float(estimator.intercept_[0]),
                "constant": None,
                "calibrated": True,
            })
        self.labels = list(labels)
        self.metadata = {
            "schema_version": CALIBRATION_SCHEMA_VERSION,
            "method": "per-label Platt scaling via logistic regression on held-out logits",
            "calibration_method": "per_label_platt_logistic_regression",
            "sample_count": int(logits.shape[0]),
            "fitting_source": "validation_fold_logits",
            "calibrated_label_count": int(len(labels) - len(uncalibrated_labels)),
            "uncalibrated_labels": uncalibrated_labels,
            **(metadata or {}),
        }
        if self.metadata.get("fitting_source") != "validation_fold_logits":
            raise ValueError("Platt fitting metadata must identify validation_fold_logits as its source.")
        return self

    def predict_proba(self, logits: np.ndarray, labels: list[str] | None = None) -> np.ndarray:
        logits = np.asarray(logits, dtype=np.float64)
        if logits.ndim != 2 or not self.parameters or logits.shape[1] != len(self.parameters):
            raise ValueError("Logit columns do not match fitted calibrator.")
        if labels is not None and list(labels) != self.labels:
            raise ValueError("Calibration label order does not match requested labels.")
        if not np.isfinite(logits).all():
            raise ValueError("Logits must be finite.")
        output = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))
        for index, values in enumerate(self.parameters):
            if values["calibrated"]:
                scaled = logits[:, index] * float(values["coef"]) + float(values["intercept"])
                output[:, index] = 1.0 / (1.0 + np.exp(-np.clip(scaled, -40, 40)))
        return output

    def calibrated_label_mask(self) -> np.ndarray:
        """Boolean mask indicating which label columns have a valid fitted Platt model."""
        return np.asarray([bool(item["calibrated"]) for item in self.parameters], dtype=bool)

    def save(self, path: str | Path) -> None:
        payload = {"schema_version": CALIBRATION_SCHEMA_VERSION, "labels": self.labels,
                   "metadata": self.metadata, "parameters": self.parameters}
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(
        cls, path: str | Path, expected_labels: list[str] | None = None,
        expected_metadata: dict | None = None,
    ) -> PerLabelPlattCalibrator:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema_version") != CALIBRATION_SCHEMA_VERSION:
            raise ValueError("Unsupported calibration schema version.")
        instance = cls()
        instance.labels = payload.get("labels", [])
        instance.metadata = payload.get("metadata", {})
        instance.parameters = payload.get("parameters", [])
        if not instance.labels or len(set(instance.labels)) != len(instance.labels) or len(instance.labels) != len(instance.parameters):
            raise ValueError("Calibration artifact has inconsistent labels and parameters.")
        for parameter in instance.parameters:
            if not isinstance(parameter, dict) or set(parameter) != {"coef", "intercept", "constant", "calibrated"}:
                raise ValueError("Calibration artifact contains an invalid per-label parameter record.")
            if not isinstance(parameter["calibrated"], bool):
                raise ValueError("Calibration fitted-state flag must be boolean.")
            if parameter["calibrated"]:
                if parameter["coef"] is None or parameter["intercept"] is None or parameter["constant"] is not None:
                    raise ValueError("Fitted calibration requires finite coefficient/intercept and no constant.")
                if not np.isfinite(float(parameter["coef"])) or not np.isfinite(float(parameter["intercept"])):
                    raise ValueError("Calibration coefficient and intercept must be finite.")
            elif any(parameter[key] is not None for key in ("coef", "intercept", "constant")):
                raise ValueError("Uncalibrated labels must not carry misleading calibration parameters.")
        if instance.metadata.get("fitting_source") != "validation_fold_logits":
            raise ValueError("Calibration artifact was not fitted from validation-fold logits.")
        if int(instance.metadata.get("sample_count", 0)) < 1:
            raise ValueError("Calibration artifact has no recorded fitting samples.")
        fitted_count = int(instance.calibrated_label_mask().sum())
        if int(instance.metadata.get("calibrated_label_count", -1)) != fitted_count:
            raise ValueError("Calibration metadata calibrated-label count is inconsistent.")
        if instance.metadata.get("uncalibrated_labels") != [
            label for label, fitted in zip(instance.labels, instance.calibrated_label_mask(), strict=True) if not fitted
        ]:
            raise ValueError("Calibration metadata uncalibrated label list is inconsistent.")
        if expected_labels is not None and instance.labels != expected_labels:
            raise ValueError("Calibration label order is incompatible with checkpoint.")
        for key, expected in (expected_metadata or {}).items():
            if instance.metadata.get(key) != expected:
                raise ValueError(f"Calibration metadata mismatch for {key}.")
        return instance


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
