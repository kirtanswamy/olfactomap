import pytest
from fastapi import HTTPException

from smell import api


class InvalidPredictor:
    labels = ["sweet", "floral"]

    def predict(self, smiles, top_k):
        raise ValueError("The supplied SMILES could not be parsed by RDKit.")


def test_api_invalid_smiles_returns_422(monkeypatch):
    monkeypatch.setattr(api, "get_predictor", lambda: InvalidPredictor())
    with pytest.raises(HTTPException) as exc:
        api.predict(api.PredictionRequest(smiles="not-a-smiles", top_k=1))
    assert exc.value.status_code == 422


def test_api_health_does_not_load_model(monkeypatch, tmp_path):
    monkeypatch.setenv("SMELL_ARTIFACT_DIR", str(tmp_path))
    monkeypatch.setattr(api, "get_predictor", lambda: pytest.fail("health must not load weights"))
    status = api.health()
    assert status["application"]["healthy"] is True
    assert status["model"]["ready"] is False
    assert status["map_index"]["ready"] is False


def test_api_top_k_is_bounded_by_loaded_label_count(monkeypatch):
    class ReadyPredictor:
        labels = ["sweet", "floral"]

        def predict(self, smiles, top_k):
            return {"top_k": top_k}

    monkeypatch.setattr(api, "get_predictor", lambda: ReadyPredictor())
    with pytest.raises(HTTPException) as exc:
        api.predict(api.PredictionRequest(smiles="CCO", top_k=3))
    assert exc.value.status_code == 422
