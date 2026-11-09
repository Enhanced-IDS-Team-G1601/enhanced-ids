# Enhanced-IDS

An explainable intrusion detection system for network security.

## Project Overview

Enhanced IDS is an explainable intrusion detection system designed to identify malicious network traffic.

The project explores two approaches:

1. Deep Learning: CNN + BiGRU + Attention with SHAP explainability, based on the selected research paper.
2. Traditional Machine Learning: Random Forest with SHAP explainability as a baseline approach.

The system is being developed and evaluated using the CICIDS2017 dataset, with NSL-KDD considered for additional evaluation.

Future work includes real-time network traffic monitoring and intrusion detection.

## datasets

- NSL-KDD
- CICIDS 2017

## Architecture

Data Preprocessing
→ Feature Selection
→ CNN
→ BiGRU
→ Attention
→ Classification
→ SHAP Explainability

## Project Structure

- `datasets/` - Dataset files
- `notebooks/` - Jupyter notebooks
- `src/` - Source code
- `models/` - Trained models
- `results/` - Results and plots
- `app/` - Application

## Note

Datasets are not stored in this GitHub repository.