# Reporting policy

- Benchmark cells start as `Not run` and remain so until all required folds and seeds have completed.
- Fold-level reports identify the split, fold and seed and retain the test-row count and valid-label count.
- Macro AUROC/AUPRC exclude labels with one class in the evaluation fold. Invalid labels are marked with a reason and counted; they are not replaced with zero.
- Head/mid/tail membership uses complete processed-dataset positive support: head `>200`, mid `50–200`, tail `20–49`.
- Precision@3 is the mean per molecule of positive labels among the top `min(3, n_labels)` predictions divided by that `k`.
- Recall@5 is the mean per molecule, over molecules with at least one positive label, of recovered positives in the top `min(5,n_labels)` divided by the molecule's total positive-label count. Zero-positive molecules are excluded and counted through the reported molecule denominator.
- ECE uses 15 equal-width bins over all flattened molecule-label probability entries, weighted by the proportion of entries in each bin. Brier score is the mean squared error over the same entries.
- Aggregation reports mean, sample standard deviation, valid-fold count, fold values, and per-fold valid-label counts.
- Final-reference UMAP is a full-data descriptive visualisation, never a held-out benchmark.

- OOF UMAP figures are produced separately for each held-out fold checkpoint and contain only that fold's held-out molecules. Different fold figures use different learned coordinate systems and must not be compared or concatenated.
- The final full-data reference UMAP is a separate descriptive visualisation. It is not an OOF plot and is not performance evidence.
- The external CV probability ensemble must contain exactly folds 0–4 for seeds 0 and 1 from one split strategy, with validation-fitted calibrators and a training InChIKey index.
