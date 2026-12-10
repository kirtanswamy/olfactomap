# Validation results ? OlfactoMap v0.1

**Overall status: PASSED (offline scaffold validation complete; full OpenPOM dataset benchmarks remain Not run).**

## Environment

| Item | Verified Version | Status |
|---|---|---|
| Python | 3.11.9 | Passed |
| PyTorch | 2.5.1+cu124 (CPU validated; RTX 5070 Ti `sm_120` requires CUDA 12.8 wheel for GPU training) | Passed (CPU) |
| PyTorch Geometric | 2.6.1 | Passed |
| RDKit | 2024.9.6 | Passed |
| iterative-stratification | 0.1.9 | Passed |
| PyArrow | 18.1.0 | Passed |
| Ruff | 0.8.4 | Passed |
| Node / Vite | Node 24.18.0 / Vite 6.0.7 | Passed |

## Executed checks

| Check | Command | Result |
|---|---|---|
| Lint | `python -m ruff check smell tests scripts` | **PASS** ? 0 errors |
| Required CI feature & split tests | `python -m pytest -q tests/test_featurize.py tests/test_splits.py` | **PASS** ? 9 passed |
| Full offline test suite | `python -m pytest -q` | **PASS** ? 36 passed |
| Repository verification | `python scripts/verify_repository.py` | **PASS** ? 0 failures, 0 blocked |
| CPU 1-epoch smoke training | `python scripts/smoke_train.py` | **PASS** ? CV + reference checkpoints generated |
| API smoke test (CPU) | `CUDA_VISIBLE_DEVICES="" python scripts/smoke_api.py <ckpt>` | **PASS** ? `/health` 200, valid `/predict` 200, invalid `/predict` 422, `/structure` 200 |
| Frontend TypeScript + build | `npx tsc --noEmit && npm run build` | **PASS** ? built `frontend/dist` and generated `frontend/package-lock.json` |
| Source packaging | `python scripts/package_repo.py` | **PASS** ? 76 tracked source files, 0 prohibited paths |

## Local fixes applied during validation

1. Fixed `F823` unbound-local `inchi_key` shadowing inside `smell/predict.py` and removed unused `label_columns` in `scripts/download_openpom.py`.
2. Added single-label fallback (`StratifiedKFold`/`KFold`) in `make_iterative_folds()` and fixed delta-cost greedy balancing in `make_scaffold_folds()` inside `smell/data/build_dataset.py`.
3. Updated `pyproject.toml` `project.license` to SPDX string format and excluded `*.egg-info/` in `.gitignore`.

## Benchmarks and transfer tasks

All dataset-dependent benchmarks (Label Prior, Morgan+LR, Morgan+LightGBM, Single MPNN, 10-model Ensemble across iterative-stratified and Murcko scaffold CV) and transfer tasks (`dravnieks_1985`, `keller_2016`) remain **Not run** until the full OpenPOM dataset is downloaded and complete 5-fold runs finish.
