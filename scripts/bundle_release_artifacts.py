"""Create a deterministic archive of the exact runtime artifacts for v1.0.0."""
from __future__ import annotations

import gzip
import hashlib
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "dist" / "olfactomap-v1.0.0-artifacts.tar.gz"


def required_paths() -> list[Path]:
    checkpoint_dir = ROOT / "artifacts/checkpoints"
    paths: set[Path] = set()
    for fold in range(5):
        for seed in (0, 1):
            stem = f"random_f{fold}_s{seed}"
            paths.update(checkpoint_dir / f"{stem}{suffix}" for suffix in (".pt", ".json", ".calibration.json"))
    paths.update(
        ROOT / relative
        for relative in (
            "artifacts/checkpoints/reference_model.pt",
            "artifacts/checkpoints/reference_model.json",
            "artifacts/embeddings/reference_map.npz",
            "artifacts/embeddings/reference_map.json",
            "artifacts/embeddings/reference_umap.joblib",
            "artifacts/embeddings/predictions_oof_random_s0.npz",
            "artifacts/embeddings/predictions_oof_random_s1.npz",
            "artifacts/embeddings/oof_export_random_s0.json",
            "artifacts/embeddings/oof_export_random_s1.json",
            "artifacts/dataset/dataset.parquet",
            "artifacts/dataset/inchikeys.json",
            "artifacts/dataset/labels.json",
            "artifacts/reports/benchmarks.json",
            "artifacts/reports/transfer_tasks.json",
        )
    )
    calibrator_dir = ROOT / "artifacts/calibrators"
    if calibrator_dir.is_dir():
        paths.update(path for path in calibrator_dir.rglob("*") if path.is_file())
    return sorted(paths, key=lambda path: path.relative_to(ROOT).as_posix())


def build_archive(paths: list[Path]) -> str:
    missing = [path.relative_to(ROOT).as_posix() for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required runtime artifacts are missing:\n" + "\n".join(missing))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("wb") as raw_file:
        with gzip.GzipFile(fileobj=raw_file, mode="wb", filename="", mtime=0, compresslevel=9) as zipped:
            with tarfile.open(fileobj=zipped, mode="w", format=tarfile.PAX_FORMAT) as archive:
                for path in paths:
                    relative = path.relative_to(ROOT).as_posix()
                    info = tarfile.TarInfo(relative)
                    info.size = path.stat().st_size
                    info.mtime = 0
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    info.mode = 0o644
                    with path.open("rb") as stream:
                        archive.addfile(info, stream)
    digest = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    OUTPUT.with_suffix(OUTPUT.suffix + ".sha256").write_text(f"{digest}  {OUTPUT.name}\n", encoding="utf-8", newline="\n")
    with tarfile.open(OUTPUT, "r:gz") as archive:
        archived = {member.name for member in archive.getmembers() if member.isfile()}
        expected = {path.relative_to(ROOT).as_posix() for path in paths}
        if archived != expected:
            raise AssertionError(f"Archive member mismatch: missing={sorted(expected - archived)}, extra={sorted(archived - expected)}")
        for member in archive.getmembers():
            if member.isfile():
                extracted = archive.extractfile(member)
                if extracted is None or len(extracted.read()) != member.size:
                    raise AssertionError(f"Archive verification failed for {member.name}")
    return digest


def main() -> int:
    paths = required_paths()
    digest = build_archive(paths)
    size_mb = OUTPUT.stat().st_size / 1_000_000
    print(f"File count: {len(paths)}")
    print(f"Archive size: {size_mb:.6f} MB ({OUTPUT.stat().st_size} bytes)")
    print(f"SHA-256: {digest}")
    print("Verified every bundled path exists and every archive member is readable.")
    print(f"Archive: {OUTPUT.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
