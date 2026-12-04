# DGAlert task runner (Linux/macOS/CI). Run every command from the repo root.
#
# Windows has no `make`. Equivalent commands in PowerShell:
#   setup:  py -3.13 -m venv venv ; venv\Scripts\python -m pip install -r requirements.txt
#   data:   venv\Scripts\python -m src.prepare_data
#   retrain-data: venv\Scripts\python -m src.prepare_retrain
#   retrain-dry-run: venv\Scripts\python -m src.retrain --dry-run
#   train:  venv\Scripts\python -m src.train
#   ablation: venv\Scripts\python -m scripts.ablation
#   report: venv\Scripts\python -m src.report
#   report-pdf: venv\Scripts\python -m pip install -r requirements-report.txt ; venv\Scripts\python -m scripts.build_report
#   mlflow-m1: venv\Scripts\python -m src.m1_snapshot
#   test:   venv\Scripts\python -m pytest -q
#   lint:   venv\Scripts\ruff check src tests scripts ; venv\Scripts\ruff format --check src tests scripts
#   serve:  venv\Scripts\python -m uvicorn src.app:app --reload
#   docker-build: docker build --build-arg GIT_SHA=$(git rev-parse --short HEAD) -t dgalert:local .
#   docker-run:   docker run --rm -p 8000:8000 --name dgalert dgalert:local

PY := venv/bin/python

.PHONY: setup data retrain-data retrain-dry-run train ablation report report-pdf mlflow-m1 test lint serve docker-build docker-run

setup:
	test -d venv || python3.13 -m venv venv
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) -m src.prepare_data

# Frozen eval set, phase-in pool and validation split (needs `make data` first)
retrain-data:
	$(PY) -m src.prepare_retrain

# One retraining round, train and gate only: models/production/ unchanged (needs retrain-data)
retrain-dry-run:
	$(PY) -m src.retrain --dry-run

train:
	$(PY) -m src.train

# Feature-set ablation: logreg and gb x 8 basic and all 15 features (about 3 min; needs `make data`)
ablation:
	$(PY) -m scripts.ablation

report:
	$(PY) -m src.report

# docs/DGAlert_Report.pdf from docs/REPORT.md (needs Chrome, Chromium or Edge; see scripts/build_report.py)
report-pdf:
	$(PY) -m pip install -r requirements-report.txt
	$(PY) -m scripts.build_report

# Copy the read-only M1 MLflow store to mlflow_m1/ and print the `mlflow ui` command
mlflow-m1:
	$(PY) -m src.m1_snapshot

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src tests scripts
	$(PY) -m ruff format --check src tests scripts

serve:
	$(PY) -m uvicorn src.app:app --reload

# Build the API image, tagged with the current commit (shown as git_sha in /health)
docker-build:
	docker build --build-arg GIT_SHA=$$(git rev-parse --short HEAD) -t dgalert:local .

# Run it on http://127.0.0.1:8000 (Ctrl+C stops and removes the container)
docker-run:
	docker run --rm -p 8000:8000 --name dgalert dgalert:local
