# OlfactoMap v0.1 implementation change report

This report inventories the source implementation assembled for `feature/principal-odor-map-v1` from the supplied `smell-ml Repository Files v0.1` specification and subsequent engineering decisions.

## Repository identity and governance

- `README.md`, `pyproject.toml`, `LICENSE`, frontend metadata and documentation use the repository identity **OlfactoMap**. The Python import package remains `smell` to avoid unnecessary namespace churn.
- `LICENSE` contains the MIT code licence. `docs/LICENSING.md`, the README and model card distinguish code licensing from third-party GoodScents/Leffingwell data rights.
- `.gitignore` excludes datasets, checkpoints, embeddings, caches, frontend dependencies/build output, local environments, source ZIPs and secrets. `artifacts/reports/` remains trackable and contains an empty `.gitkeep`.
- `.github/workflows/ci.yml` installs Python 3.11 dependencies, runs Ruff and offline tests, runs the full test suite and repository verifier, and builds the React frontend. CI does not download external data.

## Python package and data pipeline

- `smell/data/featurize.py`: versioned stereo-agnostic RDKit standardisation, canonical SMILES and InChIKey helpers, 41-D atom, 6-D bond and 10-D global features, plus PyG graph construction.
- `smell/data/build_dataset.py`: validates source schema and binary labels, canonicalises and deduplicates by InChIKey, OR-merges duplicate labels, applies minimum-positive support filtering, generates deterministic iterative-stratified and Murcko-scaffold fold columns for configured seeds, and writes Parquet, labels, InChIKeys and a provenance manifest.
- `smell/data/dataset.py`: fingerprints ordered canonical SMILES, complete targets, labels, schema versions and preprocessing configuration. Graph cache is tensor-only NPZ with a JSON manifest, checksum validation and `allow_pickle=False`.
- `scripts/download_openpom.py`: validates the OpenPOM HTTPS source and expected CSV structure, calculates SHA-256 and writes retrieval metadata. The real source header was inspected before column assumptions were added: `nonStereoSMILES`, `descriptors`, followed by binary descriptor columns.

## Models, training and evaluation

- `smell/models/mpnn.py`: NNConv + GRU message passing + Set2Set readout, optional global descriptors, supervised 256-D projection, and multi-label classifier.
- `smell/models/baselines.py`: label-prior, Morgan + per-label logistic regression, and Morgan + LightGBM baselines using the shared stereo-stripped canonicalisation and identical fold assignments.
- `smell/train.py`: deterministic fold training, validation-only early stopping, class-positive weighting, warmup/cosine scheduling, gradient clipping, validation-only Platt fitting and untouched test evaluation. Checkpoints are state dictionaries; metadata and calibrators are separate JSON.
- `smell/train_reference.py`: final full-data reference model gated on complete CV evidence; an explicit smoke-only flag is available for temporary synthetic fixture checks. This model defines the public visualisation space and is not an unbiased benchmark model.
- `smell/evaluate.py` and `smell/report.py`: macro/per-label AUROC and AUPRC, support buckets, Precision@3, Recall@5, ECE, Brier score, valid-label counts and fold aggregation. Benchmark values stay `Not run` until complete runs exist.
- `smell/calibrate.py`: per-label Platt scaling fitted only to validation-fold logits, with label/checkpoint/split/schema/sample provenance and explicit uncalibrated fallback when a label lacks both classes.

## Embeddings, inference and transfer

- `smell/embed.py`: strictly held-out per-fold OOF prediction/embedding exports with checkpoint identity and independent fold coordinate spaces; separate final-reference-model export for the unified full-data map; no raw CV embedding averaging.
- `smell/predict.py`: final-reference single-model prediction is explicitly uncalibrated. The ten-checkpoint CV ensemble averages probabilities only for unseen external InChIKeys and requires compatible metadata/calibration. Map coordinates and neighbours are supplied only by the final reference model's map index.
- `smell/transfer.py`: unbundled Dravnieks 1985 and Keller 2016 evaluation hooks that score CV fold models independently and aggregate scalar task metrics; no embedding vector averaging.

## API and frontend

- `smell/api.py`: FastAPI health/readiness, prediction, structure rendering and final-reference map endpoints. Health inspects artifact metadata without loading model weights. `top_k` is checked against the actual label count with a hard request safety cap.
- `frontend/`: React + Vite + TypeScript interface with SMILES input, five illustrative presets, RDKit-backed 2-D structure rendering, calibrated status display, and map/nearest-neighbour presentation only when final reference artifacts are present. Missing artifacts produce explicit unavailable states.

## Documentation, release, packaging and tests

- `README.md`, `MODEL_CARD.md`, `CONTRIBUTING.md`, `SECURITY.md`, `docs/ARCHITECTURE.md`, `docs/FRONTEND.md`, `docs/LICENSING.md`, `docs/REPORTING.md` and `docs/RELEASE.md` document usage, limitations, safety, licensing and artifact release policy.
- `scripts/download_release_assets.py` validates release asset checksums for model weights, metadata, labels, calibration, training InChIKeys, final map artifacts and `pom.npy`.
- `scripts/package_repo.py` creates `dist/olfactomap-source.zip` from source-only files and excludes generated/sensitive outputs.
- `scripts/verify_repository.py` checks required files, prohibited paths, fixture size, split invariants, projection dimension, documentation and benchmark status. `artifacts/reports/validation-results.md` records exact local pass/block outcomes.
- `tests/fixtures/tiny_molecules.csv` provides 50 local molecules; unit tests cover standardisation, graph/model dimensions, splits, deduplication, cache fingerprints, calibration, OOF assignment, ensemble guards, API validation, transfer hooks and downloader validation.

## Validation and delivery state

This implementation was assembled in a container directory without a `.git` checkout. The connected GitHub feature branch was re-audited before writing and still pointed to the initial commit; the local workspace cannot produce a truthful `git status --short` or `git diff --stat` against `main` without Git metadata. No source changes have been committed or pushed remotely.

Runtime validation results and environmental limitations are recorded in `artifacts/reports/repository-verification.md` and `.json`. In particular, the available container is Python 3.13 rather than the required Python 3.11 and lacks PyTorch Geometric, iterative-stratification, PyArrow, UMAP and Ruff; the npm cache is also empty and network DNS is unavailable. These omissions prevent claiming the full test, lint, dataset-builder, training, API and frontend validation procedure passed. The 50-molecule fixture is the only supplied data; no external dataset, benchmark value, checkpoint, embedding or production map is fabricated or committed. Frontend direct dependencies are pinned, but a transitive `package-lock.json` remains outstanding because the npm registry and package cache were unavailable.

No commit or push should be made until a clean Python 3.11 environment and frontend dependency installation can run every required check successfully and the complete diff is reviewed.
