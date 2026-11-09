import pandas as pd
import time
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ------------------------------------------------
# PATHS
# ------------------------------------------------

BASE = Path("datasets/CICIDS-2017/processed")
MODEL_DIR = Path("models/random_forest_ids")
RESULT_DIR = Path("results/random_forest_ids")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = BASE / "cicids2017_train_imputed.csv"
TEST_FILE = BASE / "cicids2017_test_imputed.csv"

# ------------------------------------------------
# LOAD DATA
# ------------------------------------------------

print("Loading training and testing datasets...")

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

X_train = train_df.drop(columns=["Label"]).astype("float32")
y_train = train_df["Label"]

X_test = test_df.drop(columns=["Label"]).astype("float32")
y_test = test_df["Label"]

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))
print("Features:", X_train.shape[1])
print("Classes:", y_train.nunique())

del train_df, test_df

# ------------------------------------------------
# RANDOM FOREST BASELINE
# ------------------------------------------------

print("\nInitializing Random Forest...")

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_leaf=2,
    max_features="sqrt",
    class_weight=None,
    bootstrap=True,
    max_samples=0.5,
    random_state=42,
    n_jobs=4
)

# ------------------------------------------------
# TRAIN
# ------------------------------------------------

print("\nTraining Random Forest...")

start_time = time.time()

model.fit(X_train, y_train)

training_time = time.time() - start_time

print("Training completed!")
print("Training time:", round(training_time, 2), "seconds")

# ------------------------------------------------
# PREDICTION
# ------------------------------------------------

print("\nPredicting test data...")

start_time = time.time()

y_pred = model.predict(X_test)

prediction_time = time.time() - start_time

# ------------------------------------------------
# EVALUATION
# ------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nBASELINE RESULTS")
print("=" * 55)

print("Accuracy:", round(accuracy, 4))
print("Training time:", round(training_time, 2), "seconds")
print("Prediction time:", round(prediction_time, 2), "seconds")

report = classification_report(
    y_test,
    y_pred,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print(report)

# ------------------------------------------------
# SAVE RESULTS
# ------------------------------------------------

with open(
    RESULT_DIR / "baseline_classification_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=model.classes_
)

pd.DataFrame(
    cm,
    index=model.classes_,
    columns=model.classes_
).to_csv(RESULT_DIR / "baseline_confusion_matrix.csv")

joblib.dump(
    model,
    MODEL_DIR / "random_forest_baseline.pkl"
)

print("\nModel saved successfully.")
print("Results saved successfully.")