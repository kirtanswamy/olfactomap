# Publishing model artifacts separately from source

Source releases and large artifacts are separate. Keep the Git tree limited to source, documentation, tests and lightweight verified reports.

## Release asset layout

A tagged GitHub Release should attach the following when they genuinely exist:

- `reference_model.pt` and `reference_model.json`;
- the 10 CV ensemble state dictionaries and their JSON metadata, if released for external inference;
- each CV checkpoint's `*.calibration.json` validation-fitted calibration data;
- `labels.json` and `training_inchikeys.json` (the latter prevents CV ensembles from scoring molecules already in the training set);
- final-reference `reference_map.npz`, `reference_map.json`, and `reference_umap.joblib` (joblib is trusted-local-only);
- `pom.npy` only if it has a verified provenance, dimensional definition and license basis;
- `SHA256SUMS` covering every downloadable asset.

Do not attach the source dataset unless its licence explicitly permits redistribution. Do not publish calibration files without the checkpoint identity/hash to which they belong.

## Publish

After independently reviewing licensing, benchmark completeness and artifacts, create a GitHub release and upload the assets with the GitHub CLI:

```bash
gh release create v0.1.0 \
  artifacts/checkpoints/reference_model.pt \
  artifacts/checkpoints/reference_model.json \
  artifacts/embeddings/reference_map.npz \
  artifacts/embeddings/reference_map.json \
  artifacts/embeddings/reference_umap.joblib \
  labels.json training_inchikeys.json SHA256SUMS \
  --title "OlfactoMap v0.1.0 model artifacts" \
  --notes-file docs/release-notes-v0.1.0.md
```

Adjust the asset list to files that actually exist. Generate `SHA256SUMS` using `sha256sum` and review it before upload. Do not invent missing filenames or upload placeholder reports as benchmarks.

## Download

Users can download public release assets with:

```bash
python scripts/download_release_assets.py --repo kirtanswamy/olfactomap --tag v0.1.0 --out artifacts/release
```

The downloader verifies every file against the release `SHA256SUMS`. Large artifacts remain outside the Git source tree.
