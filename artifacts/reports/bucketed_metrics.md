# Support-Bucketed Metrics ? OlfactoMap v0.1

**Status: completed** (5 folds ? 2 seeds; head > 200, mid 50?200, tail 20?49 positives).

## iterative-stratified

| Bucket | Single MPNN AUROC (Mean ? SD) | Single MPNN AUPRC (Mean ? SD) | 2-Seed OOF Ensemble AUROC | 2-Seed OOF Ensemble AUPRC |
|---|---:|---:|---:|---:|
| head | 0.84728 ? 0.00333 | 0.43750 ? 0.01248 | 0.85463 | 0.44073 |
| mid | 0.85032 ? 0.00416 | 0.24426 ? 0.01085 | 0.85945 | 0.22421 |
| tail | 0.88384 ? 0.00871 | 0.20809 ? 0.02946 | 0.88711 | 0.17149 |

## murcko-scaffold

| Bucket | Single MPNN AUROC (Mean ? SD) | Single MPNN AUPRC (Mean ? SD) | 2-Seed OOF Ensemble AUROC | 2-Seed OOF Ensemble AUPRC |
|---|---:|---:|---:|---:|
| head | 0.82229 ? 0.02690 | 0.39582 ? 0.02432 | 0.83199 | 0.39280 |
| mid | 0.81928 ? 0.02055 | 0.19444 ? 0.01029 | 0.82501 | 0.16556 |
| tail | 0.86139 ? 0.01913 | 0.19227 ? 0.03835 | 0.85918 | 0.13297 |
