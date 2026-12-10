import json

import numpy as np
import pytest
from fastapi import HTTPException
from rdkit import Chem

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
    assert status["warmup"]["enabled"] is False
    assert status["warmup"]["status"] == "idle"


def test_cors_defaults_to_local_origins_without_regex():
    origins, origin_regex = api._cors_settings({})
    assert origins == ["http://127.0.0.1:5173", "http://localhost:5173"]
    assert origin_regex is None


@pytest.mark.parametrize("environment", [{"SPACE_ID": "kirtanswamy/olfactomap-api"}, {"OLF_PRODUCTION": "1"}])
def test_cors_enables_vercel_regex_for_hosted_deployment(environment):
    origins, origin_regex = api._cors_settings(environment)
    assert origins == ["http://127.0.0.1:5173", "http://localhost:5173"]
    assert origin_regex == r"^https://.*\.vercel\.app$"


def test_cors_explicit_values_override_deployment_defaults():
    origins, origin_regex = api._cors_settings({
        "SPACE_ID": "hosted",
        "OLF_ALLOWED_ORIGINS": "https://olfactomap.example, https://www.olfactomap.example",
        "OLF_ALLOWED_ORIGIN_REGEX": r"^https://preview\.example$",
    })
    assert origins == ["https://olfactomap.example", "https://www.olfactomap.example"]
    assert origin_regex == r"^https://preview\.example$"


def test_api_top_k_is_bounded_by_loaded_label_count(monkeypatch):
    class ReadyPredictor:
        labels = ["sweet", "floral"]

        def predict(self, smiles, top_k):
            return {"top_k": top_k}

    monkeypatch.setattr(api, "get_predictor", lambda: ReadyPredictor())
    with pytest.raises(HTTPException) as exc:
        api.predict(api.PredictionRequest(smiles="CCO", top_k=3))
    assert exc.value.status_code == 422


def test_conformer_returns_real_geometry_and_descriptors():
    result = api.conformer(api.ConformerRequest(smiles="CCO"))
    assert result["canonical_smiles"] == "CCO"
    assert len(result["atoms"]) == 9
    assert {atom["element"] for atom in result["atoms"]} >= {"C", "O", "H"}
    assert result["heavy_atom_count"] == 3
    assert result["formula"] == "C2H6O"
    assert all({"id", "element", "x", "y", "z"} <= set(atom) for atom in result["atoms"])
    assert max(np.linalg.norm([atom["x"], atom["y"], atom["z"]]) for atom in result["atoms"]) == pytest.approx(3.0)


def test_mutate_sanitizes_valid_chemistry():
    result = api.mutate(api.MutationRequest(smiles="CCO", operation="swap_o_to_s"))
    assert result["ok"] is True
    assert Chem.MolFromSmiles(result["mutated_smiles"]) is not None
    assert result["mutated_smiles"] != result["original_smiles"]


def test_default_playground_molecule_supports_all_alchemy_operations():
    smiles = "CCCCOc1cc(C=O)ccc1O"
    for operation in ("swap_o_to_s", "extend_chain", "strip_methyl", "add_hydroxyl", "esterify_or_acetylate", "add_ring_or_aromatize", "wildcard"):
        result = api.mutate(api.MutationRequest(smiles=smiles, operation=operation))
        assert result["ok"], (operation, result["change_summary"])
        assert Chem.MolFromSmiles(result["mutated_smiles"]) is not None


def test_blend_averages_real_explore_profiles(monkeypatch):
    def fake_explore(request):
        values = {"CCO": (0.8, 0.2), "CC=O": (0.4, 0.6)}[request.smiles]
        return {"canonical_smiles": request.smiles, "prediction_source": "strict_oof_in_dataset", "predictions": [{"descriptor": "sweet", "probability": values[0]}, {"descriptor": "vanilla", "probability": values[1]}], "map": {"position": {"x": values[0], "y": values[1]}}}

    monkeypatch.setattr(api, "explore", fake_explore)
    result = api.blend(api.BlendRequest(smiles_list=["CCO", "CC=O"], top_k=2))
    assert result["blended_predictions"][0]["probability"] == pytest.approx(0.6)
    assert result["blended_position"]["x"] == pytest.approx(0.6)
    assert result["blended_position"]["y"] == pytest.approx(0.4)
    assert result["ingredients"][0]["prediction_source"] == "strict_oof_in_dataset"
    assert "exploratory visual approximation" in result["scope_note"]


def test_structure_svg_is_transparent_and_preserves_png_default():
    svg = api.structure("CCO", "svg")
    png = api.structure("CCO")
    assert svg.media_type == "image/svg+xml"
    assert "<svg" in svg.body.decode("utf-8")
    assert png.media_type == "image/png"


def test_map_includes_optional_semantic_fields(monkeypatch, tmp_path):
    map_dir = tmp_path / "embeddings"
    map_dir.mkdir()
    index_path = map_dir / "reference_map.npz"
    np.savez(index_path, coordinates=np.array([[1.0, 2.0]]), smiles=np.array(["CCO"]), inchikey=np.array(["KEY"]))
    metadata = {"model_role": "final_full_data_reference_model", "map_file": "reference_map.npz", "umap_model_file": "reference_umap.joblib", "projection_dim": 256, "map_sha256": api.sha256_file(index_path), "n_molecules": 1}
    (map_dir / "reference_map.json").write_text(json.dumps(metadata), encoding="utf-8")
    monkeypatch.setattr(api, "_artifact_paths", lambda: {"map_dir": map_dir})
    monkeypatch.setattr(api, "odor_semantics", lambda: {"KEY": {"family": "sweet", "top_descriptors": ["vanilla", "sweet"]}})
    result = api.map_points(limit=1)
    assert result["points"][0]["family"] == "sweet"
    assert result["points"][0]["top_descriptors"] == ["vanilla", "sweet"]


def test_explore_uses_strict_oof_for_dataset_molecule(monkeypatch, tmp_path):
    smiles = "CCO"
    key = Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / "inchikeys.json").write_text(json.dumps([key]), encoding="utf-8")
    paths = {"dataset_dir": dataset_dir, "map_dir": tmp_path / "embeddings", "checkpoint_dir": tmp_path / "checkpoints", "reference_checkpoint": tmp_path / "ref.pt"}
    monkeypatch.setattr(api, "_artifact_paths", lambda: paths)
    monkeypatch.setattr(api, "_oof_reference", lambda: {"keys": [key], "key_to_row": {key: 0}, "smiles": [smiles], "coordinates": np.array([[1.5, -2.0]]), "embeddings": np.array([[0.0, 0.0], [1.0, 0.0]]), "labels": ["sweet", "floral"], "exports": [(np.array([[0.8, 0.2]]), np.array([1]), np.array([[True, True], [True, True]]), ["sweet", "floral"]), (np.array([[0.6, 0.4]]), np.array([2]), np.array([[True, True], [True, True], [True, True]]), ["sweet", "floral"])]})
    monkeypatch.setattr(api, "_dataset_frame", lambda: __import__("pandas").DataFrame({"inchikey": [key], "smiles": [smiles], "sweet": [1], "floral": [0]}))
    monkeypatch.setattr(api, "_semantic_fields", lambda value: {"family": "sweet", "top_descriptors": ["sweet"]})
    result = api.explore(api.ExploreRequest(smiles=smiles, top_k=2))
    assert result["prediction_source"] == "strict_oof_in_dataset"
    assert result["curated_descriptors"] == ["sweet"]
    assert result["predictions"][0]["probability"] == pytest.approx(0.7)
    assert result["map"]["position"] == {"x": 1.5, "y": -2.0}
    assert "excluded this molecule from training" in result["scientific_note"]


def test_explore_keeps_unseen_ensemble_path(monkeypatch, tmp_path):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / "inchikeys.json").write_text("[]", encoding="utf-8")
    monkeypatch.setattr(api, "_artifact_paths", lambda: {"dataset_dir": dataset_dir, "map_dir": tmp_path / "map", "checkpoint_dir": tmp_path / "checkpoints", "reference_checkpoint": tmp_path / "ref.pt"})

    class Predictor:
        labels = ["sweet"]

        def predict(self, smiles, top_k):
            return {"canonical_smiles": smiles, "predictions": [{"descriptor": "sweet", "probability": 0.8, "calibrated": True}], "map": {"nearest_neighbours": []}}

    monkeypatch.setattr(api, "get_predictor", lambda: Predictor())
    result = api.explore(api.ExploreRequest(smiles="CCO", top_k=1))
    assert result["prediction_source"] == "cv_ensemble_unseen"
    assert result["predictions"][0]["probability"] == 0.8


def test_resolve_everyday_ice_cream_has_real_molecules():
    result = api.resolve_scent(api.ResolveRequest(query="ice cream"))
    assert result["mode"] == "everyday"
    assert result["title"] == "Ice Cream"
    assert len(result["ingredients"]) == 4
    assert all(Chem.MolFromSmiles(item["smiles"]) is not None for item in result["ingredients"])


@pytest.mark.parametrize("query", ["vanillin", "vanillian", "limonene", "d-limonene", "eugenol", "Butyl-Vanillin", "diacetyl", "delta-decalactone", "δ-Decalactone", "furfuryl mercaptan", "dimethylpyrazine", "guaiacol", "citral", "cinnamaldehyde", "geosmin", "menthol", "isoamyl acetate", "1-octen-3-ol"])
def test_resolve_shelf_molecule_names(query):
    result = api.resolve_scent(api.ResolveRequest(query=query))
    assert result["mode"] == "everyday"
    assert result["ingredients"]
    assert Chem.MolFromSmiles(result["ingredients"][0]["smiles"]) is not None


def test_resolve_explore_example_pills_return_http_200():
    route = next(route for route in api.app.routes if getattr(route, "path", None) == "/resolve" and "POST" in getattr(route, "methods", set()))
    assert route.status_code in (None, 200)
    for query in ("ice cream", "coffee", "rain", "vanillin", "limonene", "eugenol"):
        result = api.resolve_scent(api.ResolveRequest(query=query))
        assert result["ingredients"]


def test_blend_three_molecule_combo_returns_calibrated_schema(monkeypatch):
    smiles_list = ["SCc1ccco1", "O=CC=Cc1ccccc1", "CC1=CCC(CC1)C(=C)C"]
    for smiles in smiles_list:
        assert Chem.MolFromSmiles(smiles) is not None

    def fake_explore(request):
        return {
            "canonical_smiles": request.smiles,
            "prediction_source": "strict_oof_in_dataset",
            "predictions": [{"descriptor": "roasted", "probability": 0.72}, {"descriptor": "citrus", "probability": 0.28}],
            "map": {"position": {"x": 1.0, "y": 2.0}},
        }

    monkeypatch.setattr(api, "explore", fake_explore)
    result = api.blend(api.BlendRequest(smiles_list=smiles_list, top_k=10))
    assert len(result["ingredients"]) == 3
    assert result["blended_predictions"][0]["descriptor"] == "roasted"
    assert result["blended_predictions"][0]["probability"] == pytest.approx(0.72)


@pytest.mark.parametrize("query", ["blackcurrant", "Ribes nigrum", "bergamot"])
def test_resolve_expanded_everyday_aliases(query):
    result = api.resolve_scent(api.ResolveRequest(query=query))
    assert result["mode"] == "everyday"
    assert len(result["ingredients"]) >= 1
    assert all(Chem.MolFromSmiles(item["smiles"]) is not None for item in result["ingredients"])


def test_blend_two_molecule_combo_returns_calibrated_schema(monkeypatch):
    smiles_list = ["SCc1ccco1", "CCc1nc(C)cc(C)n1"]

    def fake_explore(request):
        return {
            "canonical_smiles": request.smiles,
            "prediction_source": "strict_oof_in_dataset",
            "predictions": [{"descriptor": "roasted", "probability": 0.72}, {"descriptor": "sweet", "probability": 0.28}],
            "map": {"position": {"x": 1.0, "y": 2.0}},
        }

    monkeypatch.setattr(api, "explore", fake_explore)
    result = api.blend(api.BlendRequest(smiles_list=smiles_list, top_k=10))
    assert len(result["ingredients"]) == 2
    assert result["blended_predictions"][0]["descriptor"] == "roasted"
    assert result["blended_position"] == {"x": 1.0, "y": 2.0}


@pytest.mark.parametrize("query", ["blackcurrant", "Ribes nigrum", "mango ice cream", "rose shampoo"])
def test_resolve_catalog_and_compositional_queries(query):
    result = api.resolve_scent(api.ResolveRequest(query=query))
    assert result["mode"] == "everyday"
    assert result["ingredients"]
    assert len(result["ingredients"]) <= 4
    assert all(Chem.MolFromSmiles(item["smiles"]) is not None for item in result["ingredients"])
    if query in {"mango ice cream", "rose shampoo"}:
        assert len({item["smiles"] for item in result["ingredients"]}) > 1


def test_resolve_fuzzy_alias_and_catalog_size():
    result = api.resolve_scent(api.ResolveRequest(query="blackcurant"))
    assert result["ingredients"]
    assert len(api._AROMA_LIBRARY) + len(api._SCENT_ALIASES) + len(api._MOLECULE_NAME_LIBRARY) >= 250


def test_resolve_suggestions_returns_live_typeahead_schema():
    results = api.resolve_suggestions("black")
    assert 1 <= len(results) <= 8
    assert all(set(item) == {"label", "category", "hint"} for item in results)


def test_health_reports_v1_diagnostics(monkeypatch):
    monkeypatch.setattr(api, "health_snapshot", lambda: {"status": "ok", "model": {"ready": False}})
    result = api.health()
    assert result["api_version"] == "1.0.0"
    assert result["resolver_entries"] >= 250
    assert result["blend_ready"] is True
    assert result["model"]["ready"] is False


def test_resolve_accepts_direct_smiles():
    result = api.resolve_scent(api.ResolveRequest(query="CCO"))
    assert result["mode"] == "molecule"
    assert result["title"] == "CCO"
    assert result["ingredients"][0]["smiles"] == "CCO"


def test_map_semantics_derive_from_binary_descriptor_columns(monkeypatch, tmp_path):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    import pandas as pd
    pd.DataFrame({"inchikey": ["KEY"], "smiles": ["CCO"], "vanilla": [1], "sweet": [1], "citrus": [0], "fold_random_s0": [0]}).to_parquet(dataset_dir / "dataset.parquet")
    (dataset_dir / "labels.json").write_text('["vanilla", "sweet", "citrus"]', encoding="utf-8")
    monkeypatch.setattr(api, "_artifact_paths", lambda: {"dataset_dir": dataset_dir})
    api.odor_semantics.cache_clear()
    assert api._semantic_fields("key")["family"] == "sweet"
    assert api._semantic_fields("KEY")["top_descriptors"] == ["vanilla", "sweet"]
    api.odor_semantics.cache_clear()
