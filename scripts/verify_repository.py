"""Check repository structure, tracked-file safety, schema docs and fixture invariants."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILES = [
    "README.md", "LICENSE", "MODEL_CARD.md", "CONTRIBUTING.md", "SECURITY.md", ".gitignore",
    "pyproject.toml", "requirements/py311.txt", "configs/base.yaml",
    "smell/data/featurize.py", "smell/data/dataset.py", "smell/data/build_dataset.py",
    "smell/models/mpnn.py", "smell/models/baselines.py", "smell/train.py", "smell/train_reference.py",
    "smell/evaluate.py", "smell/calibrate.py", "smell/embed.py", "smell/predict.py", "smell/api.py",
    "smell/transfer.py", "smell/report.py", "smell/__init__.py", "smell/data/__init__.py", "smell/models/__init__.py",
    "scripts/download_openpom.py", "scripts/package_repo.py", "scripts/smoke_train.py", "scripts/smoke_api.py",
    "scripts/download_release_assets.py", "scripts/verify_repository.py", ".github/workflows/ci.yml",
    "frontend/package.json", "frontend/src/App.tsx", "frontend/src/main.tsx",
    "frontend/src/components/MapPanel.tsx", "frontend/src/components/StructurePreview.tsx",
    "tests/fixtures/tiny_molecules.csv", "tests/test_featurize.py", "tests/test_splits.py",
    "tests/test_calibrate.py", "tests/test_oof.py", "tests/test_ensemble.py", "tests/test_api.py",
    "tests/test_evaluate.py", "tests/test_dataset_cache.py", "tests/test_transfer.py", "tests/test_download.py",
    "artifacts/reports/.gitkeep", "artifacts/reports/benchmarks.json", "artifacts/reports/bucketed_metrics.json",
    "artifacts/reports/transfer_tasks.json", "artifacts/reports/repository-verification.md",
    "artifacts/reports/validation-results.md",
    "docs/CHANGE_REPORT.md",
    "artifacts/reports/repository-verification.json", "docs/RELEASE.md", "docs/ARCHITECTURE.md",
    "docs/FRONTEND.md", "docs/LICENSING.md", "docs/REPORTING.md", "Makefile", "requirements.txt",
    "frontend/tsconfig.json", "frontend/vite.config.ts", "frontend/src/styles.css",
]
PROHIBITED_PREFIXES = (
    "artifacts/raw/", "artifacts/dataset/", "artifacts/checkpoints/", "artifacts/embeddings/",
    "frontend/node_modules/", "frontend/dist/", "node_modules/", ".venv/", "venv/",
)
PROHIBITED_SUFFIXES = {".parquet", ".pt", ".pth", ".ckpt", ".npy", ".npz", ".joblib", ".pem", ".key", ".p12", ".pfx", ".token", ".zip", ".log", ".db", ".sqlite", ".tsbuildinfo"}
PROHIBITED_NAMES = {"credentials.json", ".env", ".netrc", ".npmrc", ".pypirc", "id_rsa", "id_ed25519"}


def tracked_files() -> list[str]:
    try:
        result = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True)
        return [item for item in result.stdout.decode().split("\0") if item]
    except (subprocess.CalledProcessError, FileNotFoundError):
        excluded = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".ruff_cache", "dist", "build"}
        return [
            path.relative_to(ROOT).as_posix() for path in ROOT.rglob("*")
            if path.is_file() and not any(part in excluded for part in path.parts)
        ]


def check_fixture() -> dict:
    path = ROOT / "tests/fixtures/tiny_molecules.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {"rows": len(rows), "labels": [name for name in rows[0] if name != "smiles"],
            "passed": len(rows) == 50}


def check_split_invariants() -> dict:
    # Generate folds from the committed local fixture only; no external data/network is used.
    try:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from smell.data.build_dataset import build_dataset, mol_scaffold
        with tempfile.TemporaryDirectory(prefix="olfactomap-verify-") as temp:
            output = Path(temp) / "dataset"
            frame = build_dataset(
                ROOT / "tests/fixtures/tiny_molecules.csv", output,
                smiles_col="smiles", min_positives=1, n_folds=3, seed=17, seeds=[17],
            )
            scaffold_leaks = {}
            for row in frame[["smiles", "inchikey", "fold_scaffold_s17"]].itertuples(index=False):
                key = mol_scaffold(row[0], row[1])
                previous = scaffold_leaks.setdefault(key, int(row[2]))
                if previous != int(row[2]):
                    raise AssertionError(f"Scaffold crosses folds: {key}")
            if not frame["inchikey"].is_unique:
                raise AssertionError("InChIKey values are not unique after deduplication.")
            fold = frame["fold_random_s17"].to_numpy()
            for test_fold in range(3):
                validation_fold = (test_fold + 1) % 3
                train_keys = set(frame.loc[(fold != test_fold) & (fold != validation_fold), "inchikey"])
                validation_keys = set(frame.loc[fold == validation_fold, "inchikey"])
                test_keys = set(frame.loc[fold == test_fold, "inchikey"])
                if train_keys & validation_keys or train_keys & test_keys or validation_keys & test_keys:
                    raise AssertionError("InChIKey overlap exists between train/validation/test.")
            return {"passed": True, "rows": len(frame), "unique_inchikeys": int(frame["inchikey"].nunique()),
                    "scaffold_groups": len(scaffold_leaks), "folds": 3, "seed": 17}
    except ModuleNotFoundError as error:
        if error.name in {"torch_geometric", "iterstrat", "pyarrow"}:
            return {
                "passed": False,
                "blocked": True,
                "error": f"Required validation dependency is unavailable: {error.name}",
            }
        return {"passed": False, "error": f"{type(error).__name__}: {error}"}
    except Exception as error:
        return {"passed": False, "error": f"{type(error).__name__}: {error}"}


def check_embedding_dimensions() -> dict:
    checked = []
    import numpy as np
    for path in (ROOT / "artifacts/embeddings").glob("*.npz") if (ROOT / "artifacts/embeddings").exists() else []:
        with np.load(path, allow_pickle=False) as archive:
            if "embeddings" in archive.files:
                dimension = int(archive["embeddings"].shape[-1])
                if dimension != 256:
                    raise AssertionError(f"{path.name} embedding dimension is {dimension}, not 256")
                checked.append(path.name)
    return {"passed": True, "projection_dimension": 256, "artifact_files_checked": checked,
            "status": "checked" if checked else "Not run; no generated embeddings are present"}


def main() -> int:
    checks: dict = {}
    files = tracked_files()
    missing = [name for name in REQUIRED_FILES if not (ROOT / name).is_file()]
    checks["required_files"] = {"passed": not missing, "missing": missing, "count": len(REQUIRED_FILES)}
    prohibited = [name for name in files if name.startswith(PROHIBITED_PREFIXES)
                  or Path(name).suffix.lower() in PROHIBITED_SUFFIXES
                  or (Path(name).name.startswith(".env") and Path(name).name != ".env.example")
                  or Path(name).name in PROHIBITED_NAMES
                  or Path(name).name.startswith("secrets.")]
    checks["prohibited_tracked_paths"] = {"passed": not prohibited, "paths": prohibited}
    checks["fixture"] = check_fixture()
    checks["fixture_split_invariants"] = check_split_invariants()
    checks["embedding_dimension"] = check_embedding_dimensions()
    readme = (ROOT / "README.md").read_text(encoding="utf-8") if (ROOT / "README.md").exists() else ""
    card = (ROOT / "MODEL_CARD.md").read_text(encoding="utf-8") if (ROOT / "MODEL_CARD.md").exists() else ""
    required_readme_sections = ["Odor Map visual", "Benchmark status", "Transfer-task status", "Quickstart", "Vanillin CLI", "Data & Licensing", "Release assets"]
    checks["documentation"] = {
        "passed": all(value in readme for value in required_readme_sections) and all(
            term in card.lower() for term in ["stereo-agnostic", "concentration", "weak negatives", "mixtures", "human variability", "safety"]
        ),
        "missing_readme_sections": [value for value in required_readme_sections if value not in readme],
    }
    ignore_text = (ROOT / ".gitignore").read_text(encoding="utf-8")
    explicit_patterns = [
        "artifacts/checkpoints/", "artifacts/dataset/*.parquet", "artifacts/dataset/*.pt",
        "artifacts/embeddings/*.npy", "artifacts/embeddings/*.npz",
    ]
    checks["required_generated_artifact_ignores"] = {
        "passed": all(pattern in ignore_text for pattern in explicit_patterns),
        "missing": [pattern for pattern in explicit_patterns if pattern not in ignore_text],
    }
    checks["tracked_reports_directory"] = {
        "passed": (ROOT / "artifacts/reports/.gitkeep").is_file()
                  and (ROOT / "artifacts/reports/.gitkeep").stat().st_size == 0,
        "empty_gitkeep": (ROOT / "artifacts/reports/.gitkeep").is_file()
                         and (ROOT / "artifacts/reports/.gitkeep").stat().st_size == 0,
    }
    def _valid_benchmark_report(rel_path: str) -> bool:
        raw = (ROOT / rel_path).read_text(encoding="utf-8")
        if "Not run" in raw:
            return True
        payload = json.loads(raw)
        return payload.get("status") in {"completed", "evaluated"} and bool(payload.get("dataset_manifest_sha256"))

    checks["benchmark_claims_withheld"] = {
        "passed": all(_valid_benchmark_report(path) for path in (
            "artifacts/reports/benchmarks.json", "artifacts/reports/transfer_tasks.json"
        )),
    }
    checks["no_dataset_download_in_ci"] = {
        "passed": "download_openpom.py" not in (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"),
    }
    python_version_ok = sys.version_info[:2] == (3, 11)
    checks["python_runtime"] = {
        "passed": python_version_ok,
        "blocked": not python_version_ok,
        "actual": sys.version.split()[0],
        "required": "3.11.x",
    }
    hard_failures = [name for name, value in checks.items() if not value.get("passed", False) and not value.get("blocked", False)]
    blocked_checks = [name for name, value in checks.items() if value.get("blocked", False)]
    overall = not hard_failures and not blocked_checks
    status = "failed" if hard_failures else "blocked" if blocked_checks else "passed"
    report = {
        "repository": "kirtanswamy/olfactomap", "status": status,
        "hard_failures": hard_failures, "blocked_checks": blocked_checks,
        "checks": checks, "source_file_count": len(files),
        "source_inventory_method": "git ls-files" if (ROOT / ".git").exists() else "filesystem scan; no local Git metadata available",
        "note": "Generated data/model artifacts are intentionally absent from the source package. Local filesystem verification is not equivalent to remote Git tracked-file status when .git is unavailable.",
    }
    report_path = ROOT / "artifacts/reports/repository-verification.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    status_label = {"passed": "PASSED", "failed": "FAILED", "blocked": "BLOCKED"}[status]
    lines = ["# Repository verification", "", f"**Status: {status_label}**", "",
             f"Source files inspected: {len(files)}", "", "| Check | Result | Details |", "|---|---|---|"]
    for name, value in checks.items():
        passed = bool(value.get("passed", False))
        blocked = bool(value.get("blocked", False))
        detail = value.get("missing", value.get("paths", value.get("error", value.get("actual", "OK"))))
        result_label = "PASS" if passed else "BLOCKED" if blocked else "FAIL"
        lines.append(f"| {name} | {result_label} | `{detail}` |")
    (report_path.parent / "repository-verification.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if overall else 2 if blocked_checks and not hard_failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
