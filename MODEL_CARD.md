# OlfactoMap v1 Model Card

## Intended use

OlfactoMap v1 is a research model for predicting curated odor-descriptor annotations from the two-dimensional molecular connectivity encoded by a SMILES string. It learns a supervised 256-dimensional graph representation and a multi-label classifier. The final full-data reference model may support exploratory molecular visualisation and nearest-neighbour retrieval.

## Model architecture

The main model is an edge-conditioned PyTorch Geometric `NNConv` message-passing network with a GRU update, Set2Set graph readout, optional fixed-scale RDKit global descriptors, a 256-dimensional supervised projection and a multi-label classification head. Training uses per-label positive weighting, AdamW, five-epoch LinearLR warmup followed by cosine scheduling, gradient clipping and early stopping on validation macro AUROC. Checkpoint files contain state dictionaries; metadata is separate plain JSON.

## Version 1 scope and limitations

- **Stereo-agnostic:** all stereochemical annotations are removed before canonicalisation and graph featurisation. Enantiomers are intentionally indistinguishable in v1. No bond-stereo feature is included.
- **Single molecules:** the model does not predict mixtures, blends, interactions, synergy, masking, or mixture ratios.
- **No concentration axis:** predictions do not represent concentration, dose, threshold, volatility, release kinetics, or perceived intensity at a specified exposure.
- **Weak negatives:** absence of an odor descriptor in a curated record is not proof that a molecule does not have that odor. Binary labels are annotation-derived and incomplete.
- **Calibration:** each CV checkpoint's Platt calibrator is fitted on that checkpoint's validation-fold logits only and evaluated on the untouched test fold. Calibration quality depends on the validation sample size, label prevalence and distribution shift. The full-data reference model is not automatically calibrated; the API must report this honestly when no compatible calibration artifact exists.
- **Human variability:** odor perception varies by person, genetics, experience, context, adaptation, delivery method and environment. Dataset annotations do not capture all such variation.
- **Embedding semantics:** the 256-D representation is trained through supervised descriptor prediction. Euclidean neighbourhoods are exploratory and are not guaranteed to equal perceptual similarity. CV fold embeddings occupy independent coordinate spaces and are never merged. The unified public map uses only the final reference model and is an in-sample visualisation.
- **Transfer tasks:** Dravnieks (1985) and Keller (2016) are optional external transfer evaluations. Their datasets are not bundled, and no transfer performance is claimed until data are supplied and the tasks are executed.
- **Safety:** this model is not a safety sensor, toxicology classifier, allergen detector, exposure estimator, medical tool, or regulatory decision system. It must not be used to determine whether a substance is safe, non-toxic, edible, safe to inhale, or safe to handle.

## Data

The intended training source is the curated GoodScents + Leffingwell dataset distributed through OpenPOM/Pyrfume. Dataset rows, labels, filtering, canonicalisation, InChIKey merging and split manifests are generated locally. The third-party source material may carry restrictions separate from the code licence. Commercial use requires separate licensing clearance.

## Evaluation

Performance must be reported on held-out folds using macro AUROC, macro AUPRC, Precision@3, Recall@5, per-label metrics, head/mid/tail support buckets, ECE and Brier score. Single-class labels are marked invalid for AUROC/AUPRC and excluded from macro means with explicit valid-label counts. Fold aggregation reports mean, sample standard deviation and fold-level values. No benchmark claim is valid until all required folds and seeds finish.

## Versioning and artifacts

Feature schema: `olfactomap-graph-v1`. Molecular standardisation: `rdkit-canonical-no-stereo-v1`. Projection dimension: 256. Ensemble compatibility checks require identical label order, model configuration, feature schema, standardisation/preprocessing version and projection dimension. Calibration metadata additionally binds the calibrator to checkpoint hash, fold, split, seed, label order, method and validation fitting source.
