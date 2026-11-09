import os
import json
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RESULT_DIR = os.path.join(BASE_DIR, "evaluation_results")

EXPERIMENTS = {
    "Baseline": "",
    "Smoothed Weights": "smoothed",
    "Undersampling": "undersampling",
    "SMOTE": "smote",
    "Hybrid": "hybrid"
}

results = []

for experiment, folder in EXPERIMENTS.items():

    if folder:
        file_path = os.path.join(
        RESULT_DIR,
        folder,
        "evaluation_metrics.json"
    )
    else:
        file_path = os.path.join(
        RESULT_DIR,
        "evaluation_metrics.json"
    )

    if not os.path.exists(file_path):
        print(f"Missing results for {experiment}: {file_path}")
        continue

    with open(file_path, "r") as file:
        metrics = json.load(file)

    results.append({
        "Experiment": experiment,
        "Accuracy": metrics["accuracy"],
        "Macro Precision": metrics["macro_precision"],
        "Macro Recall": metrics["macro_recall"],
        "Macro F1": metrics["macro_f1_score"],
        "Weighted F1": metrics["weighted_f1_score"],
        "Balanced Accuracy": metrics["balanced_accuracy"]
    })

df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========\n")
print(df.to_string(index=False))

output_file = os.path.join(
    RESULT_DIR,
    "experiment_comparison.csv"
)

df.to_csv(output_file, index=False)

print("\nComparison saved to:", output_file)