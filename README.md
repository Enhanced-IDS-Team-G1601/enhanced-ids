# XAI-IDS

A local, browser-based intrusion detection research prototype. A FastAPI service evaluates network-flow features with a Random Forest classifier and an Isolation Forest anomaly detector. The dashboard supports flow analysis, traffic monitoring, SHAP explanations for Random Forest predictions, and held-out attack-family experiments.

Random Forest classifies known traffic labels. Isolation Forest flags unusual traffic; an anomaly is not confirmation of an attack. The models use scikit-learn on the CPU; GPU acceleration is not configured.

## Features

- User and Administrator roles with protected backend routes.
- Single-flow and CSV analysis, traffic simulator, and optional Scapy capture.
- Administrator tools for model metrics, explainability, robustness checks, and unseen-family evaluation.
- Leave-One-Attack-Family-Out (LOAFO) experiments for CICIDS2017 and NSL-KDD, plus labeled CSV evaluation.

## Requirements

- CPython 3.12 (see `.python-version`).
- Windows, macOS, or Linux. Live packet capture depends on Scapy and operating-system permissions; the simulator is available as a fallback.

## Run the dashboard

From the project root, create local credentials and start the app:

```powershell
python .\scripts\init_secrets.py
python .\run.py
```

Open <http://127.0.0.1:8000>. The launcher creates or reuses `.venv-stable`, installs `requirements.txt`, and starts the server. It does not train or replace saved models at startup. Keep `.env` private; `.env.example` documents the available settings.

For manual setup, create a Python 3.12 environment, install the requirements, initialize `.env`, then start Uvicorn:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python .\scripts\init_secrets.py
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

## Data

The CICIDS2017 loader uses `IDS_DATA_PATH`; by default it looks for `datasets.zip` in the user's Downloads folder. Set the variable in `.env` to a ZIP archive or extracted dataset directory. The model expects the fixed 20 numeric flow features and a `Label` column.

NSL-KDD experiments use `KDDTrain+.txt` and `KDDTest+.txt`. The default location is `Downloads/datasets 2/datasets/NSL-KDD`; override it with `IDS_NSL_KDD_TRAIN_PATH` and `IDS_NSL_KDD_TEST_PATH`.

LOAFO excludes each held-out attack family from that fold's training and threshold calibration. CICIDS2017 and NSL-KDD are processed separately. Research evaluations are CPU-intensive and do not overwrite production model artifacts. Saved LOAFO history and model backups are local generated data.

## Tests

Run the unit and API tests:

```powershell
python -m unittest discover -s tests -v
```

The tests use synthetic fixtures and do not require the full CICIDS2017 or NSL-KDD datasets.

## Project layout

```text
backend/      FastAPI routes, authentication, model, data, and evaluation logic
frontend/     HTML, CSS, and JavaScript dashboard
data/         Sample CSV and saved production model artifacts
scripts/      Credential setup, project export, and research utilities
tests/        Unit and API tests
run.py        Environment setup and local server launcher
requirements.txt
.env.example
```

The project is intended for education and research, not as a production security appliance. See [LICENSE](LICENSE).
