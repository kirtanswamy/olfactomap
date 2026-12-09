"""CPU-only one-epoch smoke training from the committed local 50-row fixture."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import yaml

from smell.data.build_dataset import build_dataset
from smell.train import train_fold
from smell.train_reference import train_reference

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="olfactomap-smoke-") as temporary:
        work = Path(temporary)
        data_dir = work / "dataset"
        build_dataset(
            ROOT / "tests/fixtures/tiny_molecules.csv", data_dir,
            smiles_col="smiles", min_positives=1, n_folds=3, seed=13, seeds=[13],
        )
        config = yaml.safe_load((ROOT / "configs/base.yaml").read_text(encoding="utf-8"))
        config["train"]["epochs"] = 1
        config["train"]["warmup_epochs"] = 1
        config["train"]["patience"] = 1
        config["train"]["batch_size"] = 8
        config["paths"]["checkpoint_dir"] = str(work / "checkpoints")
        config["paths"]["report_dir"] = str(work / "reports")
        config_path = work / "smoke.yaml"
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        result = train_fold(data_dir, config_path, "random", 0, 13, epochs_override=1, device_override="cpu")
        reference = train_reference(
            data_dir, config_path, epochs=1, seed=13, device_name="cpu", require_complete_cv=False
        )
        print(json.dumps({"status": "passed", "device": "cpu", "epochs": 1,
                          "cv_checkpoint_sha256": result["checkpoint_sha256"],
                          "reference_checkpoint_sha256": reference["checkpoint_sha256"],
                          "best_epoch": result["best_epoch"]}, indent=2))


if __name__ == "__main__":
    main()
