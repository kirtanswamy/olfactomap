"""Download named public OlfactoMap GitHub Release assets and verify SHA256SUMS."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
from pathlib import Path

ALLOWED_ASSET = re.compile(
    r"^(?:SHA256SUMS|labels\.json|training_inchikeys\.json|pom\.npy|reference_model\.(?:pt|json)|"
    r"reference_map\.(?:npz|json)|reference_umap\.joblib|"
    r"(?:random|scaffold)_f[0-4]_s[01](?:\.pt|\.json|\.calibration\.json))$"
)


def _request(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json", "User-Agent": "OlfactoMap-release-client"})
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status != 200:
            raise RuntimeError(f"GitHub release request failed with HTTP {response.status}: {url}")
        return response.read()


def download_release(repo: str, tag: str, out: Path, selected: list[str] | None = None) -> list[Path]:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ValueError("repo must be a GitHub owner/name pair.")
    api_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    release = json.loads(_request(api_url))
    assets = {asset["name"]: asset["browser_download_url"] for asset in release.get("assets", [])}
    if "SHA256SUMS" not in assets:
        raise ValueError("Release is missing the required SHA256SUMS asset.")
    checksums = _request(assets["SHA256SUMS"]).decode("utf-8")
    expected = {}
    for line in checksums.splitlines():
        if not line.strip():
            continue
        digest, filename = line.split(maxsplit=1)
        filename = filename.strip().lstrip("*")
        if not re.fullmatch(r"[a-fA-F0-9]{64}", digest) or Path(filename).name != filename:
            raise ValueError("Malformed SHA256SUMS entry.")
        expected[filename] = digest.lower()
    candidates = selected or [name for name in assets if name != "SHA256SUMS"]
    chosen = ["SHA256SUMS", *candidates]
    out.mkdir(parents=True, exist_ok=True)
    downloaded = []
    for name in chosen:
        if not ALLOWED_ASSET.fullmatch(name):
            raise ValueError(f"Refusing unrecognised release asset name: {name}")
        if name not in assets:
            raise FileNotFoundError(f"Asset {name} is not attached to release {tag}.")
        if name == "SHA256SUMS":
            payload = checksums.encode("utf-8")
        else:
            payload = _request(assets[name])
            if name not in expected:
                raise ValueError(f"No SHA-256 checksum provided for {name}.")
            actual = hashlib.sha256(payload).hexdigest()
            if actual != expected[name]:
                raise ValueError(f"SHA-256 mismatch for {name}: expected {expected[name]}, got {actual}")
        destination = out / name
        destination.write_bytes(payload)
        downloaded.append(destination)
    return downloaded


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="kirtanswamy/olfactomap")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out", type=Path, default=Path("artifacts/release"))
    parser.add_argument("--asset", action="append", dest="assets")
    args = parser.parse_args()
    files = download_release(args.repo, args.tag, args.out, args.assets)
    print(json.dumps({"downloaded": [str(item) for item in files]}, indent=2))


if __name__ == "__main__":
    main()
