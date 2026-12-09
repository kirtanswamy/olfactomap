"""Create dist/olfactomap-source.zip from source files only."""
from __future__ import annotations

import fnmatch
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "dist" / "olfactomap-source.zip"
EXCLUDED_DIRS = {
    ".git", ".venv", "venv", "env", "node_modules", "__pycache__", ".pytest_cache",
    ".ruff_cache", ".mypy_cache", "dist", "build", ".next", ".vite",
}
EXCLUDED_PREFIXES = (
    "artifacts/raw/", "artifacts/dataset/", "artifacts/checkpoints/", "artifacts/embeddings/",
    "artifacts/cache/", "frontend/node_modules/", "frontend/dist/",
)
EXCLUDED_PATTERNS = (
    ".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "*.token", "credentials.json",
    "secrets.*", ".npmrc", ".pypirc", ".netrc", "id_rsa", "id_ed25519",
    "*.parquet", "*.pt", "*.pth", "*.ckpt", "*.npy", "*.npz", "*.joblib", "*.zip", "*.tsbuildinfo",
)


def _is_excluded(relative: str) -> bool:
    parts = Path(relative).parts
    if any(part in EXCLUDED_DIRS for part in parts):
        return True
    if relative.startswith(EXCLUDED_PREFIXES):
        return True
    name = Path(relative).name
    return any(fnmatch.fnmatch(name, pattern) for pattern in EXCLUDED_PATTERNS)


def source_files() -> list[Path]:
    try:
        completed = subprocess.run(
            ["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True
        )
        candidates = [ROOT / item for item in completed.stdout.decode().split("\0") if item]
    except (subprocess.CalledProcessError, FileNotFoundError):
        candidates = [path for path in ROOT.rglob("*") if path.is_file()]
    return sorted(path for path in candidates if path.is_file() and not _is_excluded(path.relative_to(ROOT).as_posix()))


def build_package(output: Path = OUTPUT) -> list[str]:
    files = source_files()
    if not files:
        raise RuntimeError("No tracked source files found to package.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.unlink(missing_ok=True)
    members = []
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in files:
            relative = path.relative_to(ROOT).as_posix()
            archive.write(path, relative)
            members.append(relative)
    with zipfile.ZipFile(output, "r") as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise RuntimeError("Source ZIP contains duplicate paths.")
        prohibited = [name for name in names if _is_excluded(name)]
        if prohibited:
            raise RuntimeError(f"Source ZIP contains prohibited paths: {prohibited}")
        bad_suffixes = [name for name in names if Path(name).suffix.lower() in {".pt", ".pth", ".ckpt", ".npy", ".npz", ".parquet", ".joblib"}]
        if bad_suffixes:
            raise RuntimeError(f"Source ZIP contains generated model/data artifacts: {bad_suffixes}")
    print(f"Created {output.relative_to(ROOT)} ({output.stat().st_size:,} bytes; {len(members)} files)")
    for name in members:
        print(name)
    return members


if __name__ == "__main__":
    build_package()
