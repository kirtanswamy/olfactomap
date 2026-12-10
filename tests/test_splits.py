from pathlib import Path

import numpy as np
import pandas as pd

from smell.data.build_dataset import build_dataset, make_iterative_folds, make_scaffold_folds, mol_scaffold

FIXTURE = Path(__file__).parent / "fixtures" / "tiny_molecules.csv"


def test_iterative_split_is_deterministic():
    rng = np.random.default_rng(10)
    y = rng.integers(0, 2, size=(100, 5), dtype=np.int8)
    first = make_iterative_folds(y, n_folds=5, seed=42)
    second = make_iterative_folds(y, n_folds=5, seed=42)
    assert np.array_equal(first, second)
    assert set(first.tolist()) == {0, 1, 2, 3, 4}


def test_scaffold_groups_are_disjoint_including_acyclic_fallback():
    smiles = ["c1ccccc1", "Cc1ccccc1", "Oc1ccccc1", "C1CCCCC1", "CC1CCCCC1", "CCO", "CCCO"]
    keys = [str(i) for i in range(len(smiles))]
    folds = make_scaffold_folds(smiles, n_folds=3, seed=5, inchikeys=keys)
    frame = pd.DataFrame({"scaffold": [mol_scaffold(value, key) for value, key in zip(smiles, keys, strict=False)], "fold": folds})
    assert frame.groupby("scaffold")["fold"].nunique().max() == 1
    assert frame.loc[frame.scaffold.str.startswith("ACYCLIC::"), "scaffold"].nunique() == 2


def test_build_dataset_deduplicates_and_strips_stereo(tmp_path):
    output = tmp_path / "dataset"
    result = build_dataset(
        csv_path=FIXTURE, out_dir=output, smiles_col="smiles",
        min_positives=1, n_folds=2, seed=7, seeds=[7],
    )
    assert result["inchikey"].is_unique
    assert len(result) < len(pd.read_csv(FIXTURE))
    assert (output / "dataset.parquet").exists()
    assert (output / "labels.json").exists()
    assert (output / "manifest.json").exists()
    assert not any("@" in value for value in result["smiles"].tolist())
    assert {"fold_random_s7", "fold_scaffold_s7"}.issubset(result.columns)


def test_minimum_label_support_and_train_validation_test_inchikey_disjointness(tmp_path):
    output = tmp_path / "support-dataset"
    frame = build_dataset(
        csv_path=FIXTURE, out_dir=output, smiles_col="smiles",
        min_positives=3, n_folds=3, seed=23, seeds=[23],
    )
    labels = __import__("json").loads((output / "labels.json").read_text())
    assert labels == ["sweet"]
    assert all(int(frame[label].sum()) >= 3 for label in labels)
    assert frame["inchikey"].is_unique
    fold_values = frame["fold_random_s23"].to_numpy()
    for test_fold in range(3):
        validation_fold = (test_fold + 1) % 3
        train_keys = set(frame.loc[(fold_values != test_fold) & (fold_values != validation_fold), "inchikey"])
        validation_keys = set(frame.loc[fold_values == validation_fold, "inchikey"])
        test_keys = set(frame.loc[fold_values == test_fold, "inchikey"])
        assert not (train_keys & validation_keys)
        assert not (train_keys & test_keys)
        assert not (validation_keys & test_keys)
