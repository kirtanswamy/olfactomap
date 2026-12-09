# Contributing

## Environment

Use Python 3.11. Create a virtual environment and install the exact dependency set:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

For frontend work, use the exact versions in `frontend/package.json` and commit the generated npm lockfile after running `npm install` in a network-enabled development environment.

## Engineering rules

- Read the existing code and tests before changing behaviour.
- Keep all molecular input paths on `smell.data.featurize` standardisation. v1 strips stereochemistry.
- Do not add a bond-stereo feature or change the 41/6/10 v1 feature dimensions without a schema-version increment.
- Never merge CV fold embeddings into one latent space. Only the final reference model produces the unified map.
- Fit checkpoint calibration only from its validation fold. Do not calibrate from training logits or final test labels.
- Preserve held-out fold boundaries and InChIKey/scaffold disjointness.
- Do not commit datasets, weights, checkpoints, embeddings, calibration artifacts, caches, secrets, environments, frontend build output or ZIP archives.
- Keep small, verified report metadata and documentation tracked. Leave unmeasured metrics as `Not run`.
- Do not add external datasets to CI.

## Checks

```bash
ruff check smell tests scripts
pytest
python scripts/verify_repository.py
```

Run a local fixture smoke job with `python scripts/smoke_train.py`. Dataset-dependent benchmarking requires the separately licensed external source and must be reported with its generated manifest hash.

## Pull requests

Describe the scientific rationale, schema changes, leakage controls, tests and generated-artifact impact. Include no fabricated benchmark values. Do not merge directly to `main`.
