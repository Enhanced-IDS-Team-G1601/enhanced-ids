# Enhanced IDS

🌐 **Live Demo:** [Enhanced IDS – Live Dashboard](https://enhanced-ids.onrender.com)

An explainable intrusion detection system for network security research.
An explainable intrusion detection system for network security research. Enhanced IDS combines machine-learning-based attack classification, anomaly detection, model explainability, network traffic analysis, and unseen-attack evaluation in a local web-based dashboard.

The system uses a Random Forest classifier to classify network traffic and an Isolation Forest to flag anomalous traffic. SHAP-based explainability helps users understand the model's predictions.

> An anomaly is not necessarily an attack. Isolation Forest identifies unusual behavior, while the Random Forest performs attack classification.

## Features

- User and Administrator roles with protected backend routes.
- Single-flow and CSV-based traffic analysis.
- Traffic simulation and optional live packet capture using Scapy.
- Random Forest-based intrusion detection.
- Isolation Forest-based anomaly detection.
- SHAP-based explainability for model predictions.
- Model evaluation and performance metrics.
- Adversarial robustness testing.
- Unseen attack-family evaluation.
- Leave-One-Attack-Family-Out (LOAFO) experiments for CICIDS2017 and NSL-KDD.
- Research evaluation tools and analysis.

## Project Overview

Enhanced IDS explores machine-learning approaches for identifying malicious network traffic while improving the interpretability of intrusion detection predictions.

The current application includes:

- **Random Forest:** Classifies network traffic based on learned patterns.
- **Isolation Forest:** Detects unusual traffic patterns using anomaly detection.
- **SHAP:** Helps explain the contribution of features to model predictions.
- **Unseen Attack Evaluation:** Evaluates detection performance on attack families excluded from training.
- **Adversarial Testing:** Investigates the robustness of the detection models.

The project builds upon an existing intrusion detection project and extends it with additional detection, evaluation, explainability, and research functionalities.

## Datasets

The project supports experiments and evaluation using:

- CICIDS2017
- NSL-KDD

Datasets are not included in the repository. Users must configure their local dataset paths where required.

## Requirements

- Python 3.12
- Windows, macOS, or Linux
- CPU-based model execution

Live packet capture depends on Scapy and operating-system permissions. Traffic simulation can be used as an alternative.

## Run the Dashboard

From the project root:

```powershell
python .\scripts\init_secrets.py
python .\run.py
```

Open:

http://127.0.0.1:8000

The launcher creates or reuses `.venv-stable`, installs the required dependencies, and starts the server. It does not train or replace saved models at startup.

Keep `.env` private. `.env.example` documents the available settings.

### Manual Setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python .\scripts\init_secrets.py
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

## Dataset Configuration

### CICIDS2017

The CICIDS2017 loader uses `IDS_DATA_PATH`.

By default, it looks for `datasets.zip` in the user's Downloads directory. The environment variable can be configured in `.env` to point to a ZIP archive or an extracted dataset directory.

The model expects the required numeric network-flow features and a `Label` column.

### NSL-KDD

NSL-KDD experiments use:

- `KDDTrain+.txt`
- `KDDTest+.txt`

The default location is:

`Downloads/datasets 2/datasets/NSL-KDD`

The dataset paths can be overridden using:

- `IDS_NSL_KDD_TRAIN_PATH`
- `IDS_NSL_KDD_TEST_PATH`

## Research Evaluation

Leave-One-Attack-Family-Out (LOAFO) evaluation excludes the selected attack family from the training and threshold-calibration data for that evaluation fold.

CICIDS2017 and NSL-KDD are processed separately.

Research evaluations are CPU-intensive and do not overwrite the production model artifacts. Research outputs and evaluation history are generated locally.

## Testing

Run the tests using:

```powershell
python -m unittest discover -s tests -v
```

The tests use synthetic fixtures and do not require the full CICIDS2017 or NSL-KDD datasets.

## Project Structure

```text
backend/        FastAPI routes, authentication, models, data and evaluation logic
frontend/       HTML, CSS and JavaScript dashboard
data/           Sample data and saved model artifacts
scripts/        Credential setup, export and research utilities
tests/          Unit and API tests
preprocessing/   Dataset preprocessing utilities
experiments/    Research and experimental scripts
run.py          Environment setup and local server launcher
requirements.txt Python dependencies
.env.example    Example environment configuration
```

## Disclaimer

This project is intended for educational and research purposes. It is not intended to replace a production-grade intrusion detection or network security system.

## Credits and Attribution

This project builds upon an existing intrusion detection system project. Credit and attribution to the original project and its author are retained in the project's license and relevant documentation.