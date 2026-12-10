# Architecture

## Data and standardisation

OpenPOM's curated GS-LF CSV is ingested locally. The builder detects its `nonStereoSMILES`/`descriptors` metadata columns and discovers remaining binary odor-label columns from the actual header. Each molecule is parsed through RDKit, stripped of stereochemistry, canonicalised and assigned an InChIKey. Duplicate InChIKeys merge labels by elementwise maximum. Labels below the configured positive support are excluded.

## Splits

Iterative folds use `MultilabelStratifiedKFold(n_splits=5, shuffle=True, random_state=seed)`. Scaffold folds keep each non-empty Bemis–Murcko scaffold intact. Acyclic structures receive a unique `ACYCLIC::<InChIKey>` group after deduplication. Each CV run uses one test fold, the next fold for validation, and the remaining folds for training. InChIKey overlap assertions guard every partition.

## Model

The graph encoder consumes 41-D atom features, 6-D bond features and optional fixed-scale 10-D RDKit descriptors. NNConv and GRU message passing precede Set2Set pooling. The projected vector is exactly 256-D and feeds the multi-label classifier.

## Representation policy

Every CV fold checkpoint has its own coordinate system. OOF fold embeddings are stored separately. OOF scalar predictions may be assembled row-wise because each row is predicted only by its held-out fold checkpoint. A final reference model trained on all curated training rows is the sole coordinate system for the public UMAP and nearest-neighbour index. This map is descriptive and in-sample, not an unbiased benchmark.

## Calibration

Each CV checkpoint's Platt calibrator is fitted from validation-fold logits only. The final test fold is evaluated after both early stopping and calibration are fixed. Calibration metadata is bound to the checkpoint hash, label order, split, fold, seed and preprocessing schema.

## Caching and artifacts

Graph cache entries are compressed NumPy arrays (`.npz`, `allow_pickle=False`) with a JSON manifest and complete dataset/target/label/schema fingerprint. PyTorch checkpoint files contain a plain state dictionary and are loaded with `weights_only=True`. The final UMAP reducer is a locally generated joblib artifact; it is trusted-local-only.
