import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from bigru_attention import AttentionLayer


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_FILE = os.path.join(
    BASE_DIR,
    "normalized_data",
    "cicids2017_normalized.npz"
)

MVO_FILE = os.path.join(
    BASE_DIR,
    "mvo_results",
    "selected_features.npy"
)

MODEL_FILE = os.path.join(
    BASE_DIR, "saved_models", "cnn_bigru_attention_hybrid.keras"
)

RESULT_DIR = os.path.join(
    BASE_DIR, "evaluation_results", "hybrid"
)

os.makedirs(RESULT_DIR, exist_ok=True)

BATCH_SIZE = 256


# ==========================================
# 2. LOAD TEST DATA
# ==========================================

print("\nLoading test dataset...")

data = np.load(DATA_FILE)

X_test = data["X_test"]
y_test = data["y_test"]

feature_names = data["feature_names"]
class_names = data["class_names"]

selected_features = np.load(MVO_FILE)

print("Original test shape:", X_test.shape)
print("Number of classes:", len(class_names))


# ==========================================
# 3. SELECT MVO FEATURES
# ==========================================

print("\nSelecting MVO features...")

feature_indices = []

for feature in selected_features:

    matches = np.where(feature_names == feature)[0]

    if len(matches) != 1:

        raise ValueError(
            f"Invalid selected feature: {feature}"
        )

    feature_indices.append(matches[0])


X_test = X_test[:, feature_indices]

print("After feature selection:", X_test.shape)


# ==========================================
# 4. RESHAPE TEST DATA
# ==========================================

X_test = X_test[..., np.newaxis]

print("CNN test input shape:", X_test.shape)

# Verify input shape matches the model
if X_test.shape[1:] != (32, 1):
    raise ValueError(
        f"Unexpected model input shape: {X_test.shape}"
    )

# ==========================================
# 5. LOAD TRAINED MODEL
# ==========================================

print("\nLoading trained CNN-BiGRU-Attention model...")

model = tf.keras.models.load_model(
    MODEL_FILE,
    custom_objects={
        "AttentionLayer": AttentionLayer
    },
    compile=False
)

print("Model loaded successfully.")

model.summary()


# ==========================================
# 6. PREDICT TEST DATA
# ==========================================

print("\nStarting predictions...")

y_prob = model.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=1
)

y_pred = np.argmax(y_prob, axis=1)

print("\nPrediction completed.")

print("Actual labels:", y_test.shape)
print("Predicted labels:", y_pred.shape)


# ==========================================
# 7. CALCULATE PERFORMANCE METRICS
# ==========================================

print("\nCalculating evaluation metrics...")

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

balanced_accuracy = balanced_accuracy_score(
    y_test,
    y_pred
)


# ==========================================
# 8. PRINT OVERALL RESULTS
# ==========================================

print("\n==========================================")
print("CNN-BiGRU-ATTENTION HYBRID TEST RESULTS")
print("==========================================")

print(f"Accuracy:           {accuracy:.4f}")
print(f"Macro Precision:    {precision:.4f}")
print(f"Macro Recall:       {recall:.4f}")
print(f"Macro F1-score:     {f1:.4f}")
print(f"Weighted F1-score:  {weighted_f1:.4f}")
print(f"Balanced Accuracy:  {balanced_accuracy:.4f}")


# ==========================================
# 9. CLASSIFICATION REPORT
# ==========================================

print("\nGenerating classification report...")

report = classification_report(
    y_test,
    y_pred,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    zero_division=0,
    output_dict=True
)

report_df = pd.DataFrame(report).transpose()

print("\nCLASSIFICATION REPORT")

print(report_df)


report_path = os.path.join(
    RESULT_DIR,
    "classification_report.csv"
)

report_df.to_csv(report_path)


# ==========================================
# 10. CONFUSION MATRIX
# ==========================================

print("\nGenerating confusion matrix...")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=np.arange(len(class_names))
)

cm_df = pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names
)

cm_path = os.path.join(
    RESULT_DIR,
    "confusion_matrix.csv"
)

cm_df.to_csv(cm_path)


# ==========================================
# 11. PLOT CONFUSION MATRIX
# ==========================================

plt.figure(figsize=(15, 12))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

disp.plot(
    cmap="Blues",
    xticks_rotation=90,
    values_format="d"
)

plt.title(
    "CNN-BiGRU-Attention Hybrid Sampling Confusion Matrix"
)

plt.tight_layout()

plot_path = os.path.join(
    RESULT_DIR,
    "confusion_matrix.png"
)

plt.savefig(
    plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 12. SAVE OVERALL METRICS
# ==========================================

metrics = {

    "accuracy": float(accuracy),

    "macro_precision": float(precision),

    "macro_recall": float(recall),

    "macro_f1_score": float(f1),

    "weighted_f1_score": float(weighted_f1),

    "balanced_accuracy": float(balanced_accuracy)

}

metrics_path = os.path.join(
    RESULT_DIR,
    "evaluation_metrics.json"
)

with open(metrics_path, "w") as file:

    json.dump(
        metrics,
        file,
        indent=4
    )


# ==========================================
# 13. SAVE PREDICTIONS
# ==========================================

prediction_path = os.path.join(
    RESULT_DIR,
    "test_predictions.npz"
)

np.savez_compressed(
    prediction_path,
    y_true=y_test,
    y_pred=y_pred,
    y_prob=y_prob,
    class_names=class_names
)


# ==========================================
# 14. FINAL SUMMARY
# ==========================================

print("\n==========================================")
print("MODEL EVALUATION COMPLETED")
print("==========================================")

print("\nSaved results:")

print("Classification report:", report_path)

print("Confusion matrix:", cm_path)

print("Confusion matrix plot:", plot_path)

print("Evaluation metrics:", metrics_path)

print("Predictions:", prediction_path)

print("\n==========================================")