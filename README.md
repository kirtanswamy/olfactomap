# OlfactoMap

OlfactoMap is a reproducible machine-olfaction research repository for learning a stereo-agnostic molecular representation from SMILES and predicting multi-label odor descriptors. It converts canonicalized molecular structures into RDKit/PyTorch-Geometric graphs, trains an NNConv–GRU–Set2Set model with a supervised 256-dimensional projection, and evaluates generalisation with iterative-stratified and Murcko-scaffold-disjoint cross-validation. The project separates unbiased fold evaluation from a final full-data reference model used only for the descriptive public molecular map.

## Odor Map visual

![Generated placeholder only: the verified full-data reference UMAP has not been generated.](docs/images/odor-map-placeholder.svg)

**Placeholder only.** This illustration is not a dataset plot, benchmark result, model output, or real UMAP. The production map is generated only after the final reference model and its index exist.

## Benchmark status

No dataset-dependent OlfactoMap benchmark is claimed until all required folds and seeds have completed and the reports have been checked. All values below are deliberately unmeasured.

| Model | Iterative-stratified CV | Murcko scaffold CV |
|---|---:|---:|
| Label Prior | Not run | Not run |
| Morgan + Logistic Regression | Not run | Not run |
| Morgan + LightGBM | Not run | Not run |
| Single MPNN | Not run | Not run |
| 10-model Ensemble | Not run | Not run |

The 10-model ensemble (five folds × two seeds) is intended for probability inference on unseen external molecules. It is not a leakage-free 10-model OOF benchmark ensemble: for a training molecule, only the two seed-specific checkpoint(s) whose held-out test fold contains that molecule may contribute an OOF prediction. Therefore the 10-model ensemble benchmark cells remain **Not run** unless a separate labelled external evaluation set and protocol are supplied. Raw embeddings from separate CV models are never averaged or combined into one UMAP.

## Transfer-task status

The external Dravnieks and Keller task datasets are not bundled. Transfer evaluation remains unmeasured until the corresponding data and target schema are supplied.

| Transfer task | POM embedding (CV fold models) | Morgan fingerprint |
|---|---:|---:|
| `dravnieks_1985` | Not run | Not run |
| `keller_2016` | Not run | Not run |

Each CV model is evaluated independently in its own representation space. Transfer metrics are aggregated across fold models; embedding vectors are not pooled or averaged.

## Quickstart

Python 3.11 is the supported runtime. The application dependency set is pinned in `requirements/py311.txt` and declared in `pyproject.toml`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
ruff check smell tests scripts
pytest
```

For a CUDA installation, first install the PyTorch wheel matching the host CUDA runtime, then install the remaining pinned dependencies. The 50-molecule fixture is local and CI never downloads OpenPOM data.

### Build the dataset

```bash
python scripts/download_openpom.py
smell-build-dataset \
  --csv artifacts/raw/curated_GS_LF_merged_4983.csv \
  --source-url https://raw.githubusercontent.com/BioMachineLearning/openpom/main/openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv \
  --out artifacts/dataset \
  --min-positives 20 \
  --folds 5 \
  --seeds 0,1
cat artifacts/dataset/manifest.json
```

The downloader validates the HTTPS host/path, HTTP response, CSV row widths, the `nonStereoSMILES` and `descriptors` columns, and binary odor columns. It discovers the label columns dynamically; the observed upstream CSV header has 140 columns: those two metadata columns plus 138 binary odor-label columns. If the upstream schema changes, the downloader fails rather than guessing.

The dataset builder strips stereochemistry, canonicalizes structures, computes InChIKeys, merges duplicate labels with elementwise maximum (logical OR), filters labels below the configured positive-support threshold, and writes deterministic fold columns for every supplied seed. Acyclic molecules receive deterministic molecule-specific scaffold fallback groups after deduplication.

### Train and evaluate

```bash
# Run one fold, then repeat all folds and seeds with the supplied script.
smell-train --data artifacts/dataset --config configs/base.yaml --split random --fold 0 --seed 0
bash scripts/train_cv.sh

# Classical baselines use the same test and training partitions as the MPNN.
python -m smell.models.baselines --split random --seed 0 --fold 0 --model prior
python -m smell.models.baselines --split random --seed 0 --fold 0 --model morgan_lr
python -m smell.models.baselines --split random --seed 0 --fold 0 --model morgan_lightgbm

# Aggregate completed fold reports only.
smell-report --reports artifacts/reports --split random --seed 0
smell-report --reports artifacts/reports --split scaffold --seed 0
```

### Vanillin CLI prediction

For calibrated predictions on unseen external molecules, the CV ensemble requires exactly ten compatible checkpoints (five folds × two seeds), their validation-only calibration JSON files, and the processed dataset's `inchikeys.json` guard. The CLI rejects a molecule that is already in the curated training data; those molecules must be evaluated with strict OOF exports instead. The optional map position and nearest neighbours additionally require the final reference map artifacts.

```bash
smell-predict \
  --smiles "COc1cc(C=O)ccc1O" \
  --checkpoint artifacts/checkpoints/reference_model.pt \
  --top-k 10
```

A single `--checkpoint` is reserved for the final full-data reference model and its sigmoid scores are explicitly uncalibrated. This Vanillin example may be in the curated training set, so it deliberately uses the reference model and must not be interpreted as held-out performance evidence. For an unseen external molecule, use `--ensemble-pattern "random_f*_s*.pt"` with `--checkpoint-dir`, `--training-keys`, `--reference-checkpoint`, and `--map-dir`; the ten compatible CV models provide validation-calibrated probability ensembling, while the final reference model alone supplies map coordinates and neighbours. CV checkpoints cannot be used as standalone production predictors.

### FastAPI

```bash
uvicorn smell.api:app --host 127.0.0.1 --port 8000
```

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"smiles":"COc1cc(C=O)ccc1O","top_k":10}'
```

`/health` inspects application and artifact readiness without loading model weights. `/predict` returns the canonical SMILES, top-k descriptors, calibration status, artifact schema versions and—only when the final reference map is ready—its map location and five nearest reference molecules. `/structure` renders a 2-D RDKit structure without model artifacts. `/map` serves the final reference map only; fold-specific OOF embeddings are never shown as a unified map.

## Reference model and embedding policy

Cross-validation checkpoints are used for unbiased held-out predictions, fold-specific embeddings, calibration evaluation and transfer-task evaluation. Each fold checkpoint has its own 256-dimensional coordinate system. OOF embeddings are saved separately per split, fold and seed, together with row indices and checkpoint identity.

After hyperparameters and CV evaluation are fixed, train one full-data reference model using a fixed epoch count selected from completed CV runs:

```bash
smell-train-reference --data artifacts/dataset --config configs/base.yaml --epochs 60 --seed 0 --device cpu
smell-embed final-reference --data artifacts/dataset --checkpoints artifacts/checkpoints --out artifacts/embeddings
```

The example epoch count is illustrative; select it from completed CV evidence rather than copying it blindly. This final model alone defines the unified reference UMAP, nearest-neighbour index and external query coordinate system. Its in-sample map is descriptive visualisation, not held-out performance evidence. No raw fold embeddings are averaged. External-anchor Procrustes alignment is deferred and disabled in v1.

## Model card and known limitations

See [MODEL_CARD.md](MODEL_CARD.md). In brief, v1 is stereo-agnostic, models single molecules, has no concentration axis, treats missing odor annotations as weak negatives, and cannot represent mixtures or human-to-human variability. Calibrated outputs are statistical estimates over dataset labels, not measured odor intensity. The model is not intended for safety, toxicology, exposure, health, or regulatory decisions.

## Data & Licensing

The curated GoodScents + Leffingwell data are obtained through the OpenPOM/Pyrfume ecosystem for research and benchmarking. The OpenPOM repository distributes a curated GS-LF CSV, but the MIT licence on code does not grant ownership of or commercial rights to the underlying third-party GoodScents or Leffingwell material. **Separate commercial licensing clearance is required before any commercial use, redistribution, or commercial deployment of dataset-derived artifacts.** Users are responsible for confirming current source terms and obtaining permissions from the relevant rights holders. No external dataset is committed to this repository. The dataset downloader records source URL, retrieval date, SHA-256, schema and row counts in generated manifests.

Upstream references: [OpenPOM repository and curated dataset](https://github.com/BioMachineLearning/openpom), [curated CSV](https://raw.githubusercontent.com/BioMachineLearning/openpom/main/openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv), and [Pyrfume](https://pyrfume.org/).

## Release assets

Large model artifacts are published separately from source code as GitHub Release assets. The asset set may include the CV ensemble weights and JSON metadata, per-checkpoint calibration JSON files, `labels.json`, the final reference checkpoint and metadata, reference map/index assets, and `pom.npy` where legitimately available. See [docs/RELEASE.md](docs/RELEASE.md) and run:

```bash
python scripts/download_release_assets.py --repo kirtanswamy/olfactomap --tag v0.1.0 --out artifacts/release
```

Release assets must include `SHA256SUMS`; the downloader verifies each downloaded file. Do not commit datasets, checkpoints, calibration artifacts, embeddings, `.npy`/`.npz` files, or source ZIPs.
