import os
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RESULT_DIR = os.path.join(
    BASE_DIR, "evaluation_results", "smote"
)

data = np.load(
    os.path.join(RESULT_DIR, "test_predictions.npz")
)

y_true = data["y_true"]
y_pred = data["y_pred"]
class_names = data["class_names"]

# Actual and predicted class counts
actual_counts = np.bincount(
    y_true, minlength=len(class_names)
)

predicted_counts = np.bincount(
    y_pred, minlength=len(class_names)
)

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=np.arange(len(class_names))
)

results = []

for i, name in enumerate(class_names):

    correct = cm[i, i]
    total = actual_counts[i]

    recall = correct / total if total else 0

    results.append({
        "Class": name,
        "Actual Samples": actual_counts[i],
        "Predicted Samples": predicted_counts[i],
        "Correct Predictions": correct,
        "Incorrect Predictions": total - correct,
        "Recall": round(recall, 4)
    })

df = pd.DataFrame(results)

print("\nSMOTE ERROR ANALYSIS")
print(df.to_string(index=False))

print("\nTOP MISCLASSIFICATIONS")

for i, name in enumerate(class_names):

    errors = cm[i].copy()
    errors[i] = 0

    if errors.sum() > 0:
        j = np.argmax(errors)

        print(
            f"{name} predicted as {class_names[j]}: "
            f"{errors[j]} samples"
        )

df.to_csv(
    os.path.join(RESULT_DIR, "smote_error_analysis.csv"),
    index=False
)

print("\nAnalysis saved successfully.")