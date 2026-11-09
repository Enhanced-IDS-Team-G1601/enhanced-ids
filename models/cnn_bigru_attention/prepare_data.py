import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

DATA_DIR = os.path.join(
    BASE_DIR, "datasets", "CICIDS-2017", "processed"
)

TRAIN_PATH = os.path.join(
    DATA_DIR, "cicids2017_train_imputed.csv"
)

TEST_PATH = os.path.join(
    DATA_DIR, "cicids2017_test_imputed.csv"
)

OUTPUT_DIR = os.path.join(
    os.path.dirname(__file__), "prepared_data"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# 2. LOAD DATASETS
# ==========================================

print("\nLoading CICIDS2017 datasets...")

if not os.path.exists(TRAIN_PATH):
    raise FileNotFoundError(f"Training file not found: {TRAIN_PATH}")

if not os.path.exists(TEST_PATH):
    raise FileNotFoundError(f"Testing file not found: {TEST_PATH}")

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

print("\nTraining shape:", train_df.shape)
print("Testing shape:", test_df.shape)


# ==========================================
# 3. SEPARATE FEATURES AND LABELS
# ==========================================

TARGET_COLUMN = "Label"

if TARGET_COLUMN not in train_df.columns:
    raise ValueError("Label column missing in training data.")

if TARGET_COLUMN not in test_df.columns:
    raise ValueError("Label column missing in testing data.")

X_train = train_df.drop(columns=[TARGET_COLUMN])
y_train = train_df[TARGET_COLUMN].astype(str).str.strip()

X_test = test_df.drop(columns=[TARGET_COLUMN])
y_test = test_df[TARGET_COLUMN].astype(str).str.strip()

print("\nNumber of training features:", X_train.shape[1])
print("Number of testing features:", X_test.shape[1])


# ==========================================
# 4. VERIFY FEATURE CONSISTENCY
# ==========================================

if list(X_train.columns) != list(X_test.columns):
    raise ValueError(
        "Training and testing feature columns do not match!"
    )

print("\nFeature columns match successfully.")


# ==========================================
# 5. CHECK DATA QUALITY
# ==========================================

print("\nChecking missing values...")

print("Training missing values:", X_train.isnull().sum().sum())
print("Testing missing values:", X_test.isnull().sum().sum())

print("\nChecking infinite values...")

train_inf = np.isinf(X_train.select_dtypes(include=np.number)).sum().sum()
test_inf = np.isinf(X_test.select_dtypes(include=np.number)).sum().sum()

print("Training infinite values:", train_inf)
print("Testing infinite values:", test_inf)

if train_inf > 0 or test_inf > 0:
    raise ValueError("Infinite values detected in dataset.")

if X_train.isnull().sum().sum() > 0:
    raise ValueError("Missing values detected in training data.")

if X_test.isnull().sum().sum() > 0:
    raise ValueError("Missing values detected in testing data.")


# ==========================================
# 6. ENCODE ATTACK LABELS
# ==========================================

print("\nEncoding attack labels...")

label_encoder = LabelEncoder()

label_encoder.fit(
    pd.concat([y_train, y_test], ignore_index=True)
)

y_train_encoded = label_encoder.transform(y_train)
y_test_encoded = label_encoder.transform(y_test)

print("\nAttack classes:")

for index, class_name in enumerate(label_encoder.classes_):
    print(f"{index}: {class_name}")


# ==========================================
# 7. SAVE PREPARED DATA
# ==========================================

print("\nSaving prepared datasets...")

np.savez_compressed(
    os.path.join(OUTPUT_DIR, "cicids2017_prepared.npz"),
    X_train=X_train.to_numpy(dtype=np.float32),
    X_test=X_test.to_numpy(dtype=np.float32),
    y_train=y_train_encoded,
    y_test=y_test_encoded,
    feature_names=np.array(X_train.columns, dtype=str),
    class_names=np.array(label_encoder.classes_, dtype=str)
)

print("\n==========================================")
print("DATA PREPARATION COMPLETED SUCCESSFULLY")
print("==========================================")

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Features:", X_train.shape[1])
print("Attack classes:", len(label_encoder.classes_))

print("\nOutput saved at:")
print(OUTPUT_DIR)
