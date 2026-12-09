.PHONY: setup lint test data baseline train-smoke report package verify frontend-install frontend-build api-smoke

setup:
	python -m pip install --upgrade pip
	python -m pip install -e ".[dev]"

lint:
	ruff check smell tests scripts

test:
	pytest

data:
	python scripts/download_openpom.py
	smell-build-dataset --csv artifacts/raw/curated_GS_LF_merged_4983.csv --source-url https://raw.githubusercontent.com/BioMachineLearning/openpom/main/openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv --out artifacts/dataset --min-positives 20 --folds 5 --seeds 0,1

baseline:
	@for split in random scaffold; do \
	  for seed in 0 1; do \
	    for fold in 0 1 2 3 4; do \
	      for model in prior morgan_lr morgan_lightgbm; do \
	        python -m smell.models.baselines --data artifacts/dataset --split $$split --seed $$seed --fold $$fold --model $$model; \
	      done; \
	    done; \
	  done; \
	done

train-smoke:
	python scripts/smoke_train.py

report:
	smell-report --reports artifacts/reports --split random
	smell-report --reports artifacts/reports --split scaffold

verify:
	python scripts/verify_repository.py

package:
	python scripts/package_repo.py

frontend-install:
	cd frontend && npm install

frontend-build:
	cd frontend && npm run build

api-smoke:
	python scripts/smoke_api.py
