"""Download and validate the curated OpenPOM GS-LF CSV (never called by CI)."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

URL = "https://raw.githubusercontent.com/BioMachineLearning/openpom/main/openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv"
OUT = Path("artifacts/raw/curated_GS_LF_merged_4983.csv")
ALLOWED_HOST = "raw.githubusercontent.com"


def validate_source_url(url: str) -> None:
    parsed = urlparse(url)
    allowed_paths = (
        "/BioMachineLearning/openpom/main/openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv",
        "/ARY2260/openpom/main/openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv",
    )
    if parsed.scheme != "https" or parsed.hostname != ALLOWED_HOST or parsed.path not in allowed_paths:
        raise ValueError("Refusing unrecognised upstream URL; verify the OpenPOM repository path before changing it.")


def validate_csv(path: Path) -> dict:
    row_count = 0
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        try:
            header = next(reader)
        except StopIteration as error:
            raise ValueError("Upstream CSV is empty.") from error
        if len(header) < 3 or header[0] != "nonStereoSMILES" or header[1] != "descriptors":
            raise ValueError(
                "Unexpected OpenPOM schema: expected first columns nonStereoSMILES, descriptors, followed by odor-label columns; inspect upstream changes."
            )
        if len(set(header)) != len(header):
            raise ValueError("Upstream CSV contains duplicate column names.")
        for line_number, row in enumerate(reader, start=2):
            if len(row) != len(header):
                raise ValueError(f"CSV row {line_number} has {len(row)} fields; expected {len(header)}.")
            if not row[0].strip():
                raise ValueError(f"CSV row {line_number} has an empty molecular SMILES field.")
            for label in row[2:]:
                if label not in {"0", "1", "0.0", "1.0"}:
                    raise ValueError(f"CSV row {line_number} contains a non-binary value in odor-label column.")
            row_count += 1
    return {"columns": len(header), "label_columns": len(header) - 2,
            "smiles_column": header[0], "descriptor_summary_column": header[1], "source_rows": row_count}


def main() -> None:
    validate_source_url(URL)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(URL, headers={"User-Agent": "OlfactoMap-research-pipeline/0.1"})
    with urllib.request.urlopen(request, timeout=45) as response:
        if response.status != 200:
            raise RuntimeError(f"OpenPOM download returned HTTP {response.status}.")
        validate_source_url(response.geturl())
        payload = response.read()
    fd, temporary_name = tempfile.mkstemp(prefix="openpom-", suffix=".csv", dir=OUT.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
        temporary = Path(temporary_name)
        schema = validate_csv(temporary)
        digest = hashlib.sha256(payload).hexdigest()
        temporary.replace(OUT)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise
    manifest = {
        "source_url": URL,
        "retrieval_date_utc": datetime.now(UTC).isoformat(),
        "sha256": digest,
        "file": OUT.name,
        "bytes": len(payload),
        "schema": schema,
        "validation": "passed",
        "commercial_use": "not granted; obtain separate GoodScents and Leffingwell licensing clearance",
    }
    (OUT.parent / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
