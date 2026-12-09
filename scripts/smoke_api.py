"""Exercise /health and valid/invalid /predict using a local smoke checkpoint."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from smell.api import app


def main() -> None:
    checkpoint = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if checkpoint is None or not checkpoint.is_file():
        raise FileNotFoundError("Pass the final-reference smoke checkpoint path as the first argument.")
    os.environ["SMELL_CHECKPOINT"] = str(checkpoint)
    os.environ.setdefault("SMELL_DEVICE", "cpu")
    TestClient(app)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200 and health.json()["application"]["healthy"]
        valid = client.post("/predict", json={"smiles": "COc1cc(C=O)ccc1O", "top_k": 2})
        assert valid.status_code == 200, valid.text
        invalid = client.post("/predict", json={"smiles": "not-a-smiles", "top_k": 2})
        assert invalid.status_code == 422, invalid.text
        structure = client.get("/structure", params={"smiles": "COc1cc(C=O)ccc1O"})
        assert structure.status_code == 200 and structure.headers["content-type"].startswith("image/png")
        print({"health": health.status_code, "valid_predict": valid.status_code,
               "invalid_predict": invalid.status_code, "structure": structure.status_code,
               "calibrated": valid.json()["calibration"]["applied"]})


if __name__ == "__main__":
    main()
