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


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_FILE = os.path.join(
    BASE_DIR,
    "normalized_data",
    "cicids2017_normalized.npz"
)

MVO_FILE = os.path.join(
    BASE_DIR,
    "mvo_results",
    "refined",
    "selected_features.npy"
)

SPLIT_FILE = os.path.join(
    BASE_DIR,
    "prepared_data",
    "cicids2017_train_val_indices.npz"
)

MODEL_FILE = os.path.join(
    BASE_DIR,
    "saved_models",
    "refined_hybrid",
    "cnn_bigru_attention_hybrid_refined.keras"
)

RESULT_DIR = os.path.join(
    BASE_DIR,
    "evaluation_results",
    "refined_hybrid_validation"
)

os.makedirs(RESULT_DIR, exist_ok=True)

BATCH_SIZE = 256
EXPECTED_FEATURE_COUNT = 27


# ============================================================
# 2. CHECK REQUIRED FILES
# ============================================================

for required_file in (DATA_FILE, MVO_FILE, SPLIT_FILE, MODEL_FILE):
    if not os.path.exists(required_file):
        raise FileNotFoundError(
            f"Required file not found:\n{required_file}"
        )


# ============================================================
# 3. LOAD NORMALIZED TRAINING DATA AND VALIDATION INDICES
# ============================================================

print("\nLoading normalized CICIDS-2017 data...")

data = np.load(DATA_FILE, allow_pickle=True)

X_all = data["X_train"]
y_all = np.asarray(data["y_train"]).reshape(-1)

feature_names = data["feature_names"]
class_names = np.asarray(data["class_names"]).astype(str)

print("Normalized training data:", X_all.shape)
print("Number of classes:", len(class_names))

print("\nLoading shared outer validation indices...")

with np.load(SPLIT_FILE) as split_data:
    if "val_indices" not in split_data.files:
        raise KeyError("The split file does not contain 'val_indices'.")

    val_indices = split_data["val_indices"].astype(int)

if len(val_indices) == 0:
    raise ValueError("Validation indices are empty.")

if val_indices.min() < 0 or val_indices.max() >= len(y_all):
    raise IndexError("Validation indices are outside the training data range.")

print("Outer validation records:", len(val_indices))


# ============================================================
# 4. LOAD REFINED MVO FEATURES
# ============================================================

print("\nLoading refined MVO-selected features...")

selected_features = np.load(MVO_FILE, allow_pickle=True)

print("Selected feature count:", len(selected_features))

if len(selected_features) != EXPECTED_FEATURE_COUNT:
    raise ValueError(
        f"Expected {EXPECTED_FEATURE_COUNT} refined features, "
        f"but found {len(selected_features)}."
    )

feature_indices = []

for feature in selected_features:
    matches = np.where(feature_names == feature)[0]

    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one match for feature {feature!r}; "
            f"found {len(matches)}."
        )

    feature_indices.append(int(matches[0]))

feature_indices = np.asarray(feature_indices, dtype=int)

if len(np.unique(feature_indices)) != len(feature_indices):
    raise ValueError("The refined MVO feature list contains duplicates.")

X_val = X_all[val_indices][:, feature_indices]
y_val = y_all[val_indices]

print("Validation data after feature selection:", X_val.shape)

# CNN expects (samples, features, channels).
X_val = np.asarray(X_val, dtype=np.float32)[..., np.newaxis]
y_val = np.asarray(y_val, dtype=np.int32)

print("CNN validation input:", X_val.shape)

if X_val.shape[1:] != (EXPECTED_FEATURE_COUNT, 1):
    raise ValueError(
        f"Unexpected validation input shape: {X_val.shape}"
    )


# ============================================================
# 5. LOAD REFINED MODEL
# ============================================================

print("\nLoading refined CNN-BiGRU-Attention model...")

model = tf.keras.models.load_model(
    MODEL_FILE,
    custom_objects={"AttentionLayer": AttentionLayer},
    compile=False
)

print("Refined model loaded successfully.")
print("Model input shape:", model.input_shape)
print("Model output shape:", model.output_shape)

if tuple(model.input_shape[1:]) != (EXPECTED_FEATURE_COUNT, 1):
    raise ValueError(
        "Model input shape does not match the 27-feature validation data. "
        f"Model expects {model.input_shape}, data has {X_val.shape}."
    )

if model.output_shape[-1] != len(class_names):
    raise ValueError(
        "Model output class count does not match class_names."
    )


# ============================================================
# 6. PREDICT OUTER VALIDATION DATA
# ============================================================

print("\nPredicting outer validation data...")

y_prob = model.predict(
    X_val,
    batch_size=BATCH_SIZE,
    verbose=1
)

y_pred = np.argmax(y_prob, axis=1)

print("Validation prediction completed.")
print("Actual labels:", y_val.shape)
print("Predicted labels:", y_pred.shape)


# ============================================================
# 7. OVERALL VALIDATION METRICS
# ============================================================

print("\nCalculating validation metrics...")

metrics = {
    "validation_accuracy": float(
        accuracy_score(y_val, y_pred)
    ),
    "macro_precision": float(
        precision_score(y_val, y_pred, average="macro", zero_division=0)
    ),
    "macro_recall": float(
        recall_score(y_val, y_pred, average="macro", zero_division=0)
    ),
    "macro_f1_score": float(
        f1_score(y_val, y_pred, average="macro", zero_division=0)
    ),
    "weighted_f1_score": float(
        f1_score(y_val, y_pred, average="weighted", zero_division=0)
    ),
    "balanced_accuracy": float(
        balanced_accuracy_score(y_val, y_pred)
    ),
    "validation_records": int(len(y_val)),
    "selected_feature_count": int(len(selected_features)),
    "selected_features": [str(x) for x in selected_features],
    "test_set_used": False
}

print("\n==============================================")
print("REFINED CNN-BiGRU-ATTENTION VALIDATION RESULTS")
print("==============================================")

for metric_name, metric_value in metrics.items():
    if isinstance(metric_value, float):
        print(f"{metric_name}: {metric_value:.6f}")
    elif metric_name not in ("selected_features",):
        print(f"{metric_name}: {metric_value}")


# ============================================================
# 8. CLASSIFICATION REPORT
# ============================================================

print("\nGenerating per-class classification report...")

report = classification_report(
    y_val,
    y_pred,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    zero_division=0,
    output_dict=True
)

report_df = pd.DataFrame(report).transpose()

report_path = os.path.join(
    RESULT_DIR,
    "refined_validation_classification_report.csv"
)

report_df.to_csv(report_path)

print(report_df)


# ============================================================
# 9. CONFUSION MATRIX
# ============================================================

print("\nGenerating confusion matrix...")

cm = confusion_matrix(
    y_val,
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
    "refined_validation_confusion_matrix.csv"
)

cm_df.to_csv(cm_path)


# ============================================================
# 10. CONFUSION MATRIX PLOT
# ============================================================

fig, ax = plt.subplots(figsize=(16, 13))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=90,
    values_format="d",
    colorbar=False
)

ax.set_title(
    "Refined CNN-BiGRU-Attention - Outer Validation Confusion Matrix"
)

fig.tight_layout()

plot_path = os.path.join(
    RESULT_DIR,
    "refined_validation_confusion_matrix.png"
)

fig.savefig(
    plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 11. ACTUAL VS PREDICTED CLASS DISTRIBUTION
# ============================================================

actual_counts = np.bincount(
    y_val,
    minlength=len(class_names)
)

predicted_counts = np.bincount(
    y_pred,
    minlength=len(class_names)
)

distribution_df = pd.DataFrame({
    "class_name": class_names,
    "actual_validation_count": actual_counts,
    "predicted_validation_count": predicted_counts
})

distribution_path = os.path.join(
    RESULT_DIR,
    "refined_validation_class_distribution.csv"
)

distribution_df.to_csv(distribution_path, index=False)

print("\nActual versus predicted class distribution:")
print(distribution_df.to_string(index=False))


# ============================================================
# 12. TOP MISCLASSIFICATIONS
# ============================================================

misclassification_rows = []

for actual_id in range(len(class_names)):
    for predicted_id in range(len(class_names)):
        if actual_id == predicted_id:
            continue

        count = int(cm[actual_id, predicted_id])

        if count > 0:
            misclassification_rows.append({
                "actual_class": class_names[actual_id],
                "predicted_class": class_names[predicted_id],
                "count": count
            })

misclassification_df = pd.DataFrame(
    misclassification_rows,
    columns=["actual_class", "predicted_class", "count"]
)

if not misclassification_df.empty:
    misclassification_df = misclassification_df.sort_values(
        "count",
        ascending=False
    )

top_errors_path = os.path.join(
    RESULT_DIR,
    "refined_validation_top_misclassifications.csv"
)

misclassification_df.to_csv(top_errors_path, index=False)

print("\nTop 20 misclassifications:")
print(misclassification_df.head(20).to_string(index=False))


# ============================================================
# 13. SAVE METRICS AND PREDICTIONS
# ============================================================

metrics_path = os.path.join(
    RESULT_DIR,
    "refined_validation_metrics.json"
)

with open(metrics_path, "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4)

prediction_path = os.path.join(
    RESULT_DIR,
    "refined_validation_predictions.npz"
)

np.savez_compressed(
    prediction_path,
    y_true=y_val,
    y_pred=y_pred,
    y_prob=y_prob,
    class_names=class_names,
    selected_features=selected_features,
    validation_indices=val_indices
)


# ============================================================
# 14. FINAL SUMMARY
# ============================================================

print("\n==============================================")
print("REFINED VALIDATION EVALUATION COMPLETED")
print("==============================================")
print("Classification report:", report_path)
print("Confusion matrix CSV:", cm_path)
print("Confusion matrix plot:", plot_path)
print("Class distribution:", distribution_path)
print("Top misclassifications:", top_errors_path)
print("Metrics:", metrics_path)
print("Predictions:", prediction_path)
print("\nThe untouched CICIDS test set was NOT used.")
print("==============================================")
