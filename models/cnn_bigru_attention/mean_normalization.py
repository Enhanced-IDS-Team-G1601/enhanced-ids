import os
import numpy as np

# ==========================================
# 1. PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_DIR = os.path.join(BASE_DIR, "prepared_data")

OUTPUT_DIR = os.path.join(BASE_DIR, "normalized_data")

os.makedirs(OUTPUT_DIR, exist_ok=True)

INPUT_FILE = os.path.join(
    INPUT_DIR, "cicids2017_prepared.npz"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR, "cicids2017_normalized.npz"
)


# ==========================================
# 2. LOAD PREPARED DATA
# ==========================================

print("\nLoading prepared dataset...")

data = np.load(INPUT_FILE)

X_train = data["X_train"]
X_test = data["X_test"]

y_train = data["y_train"]
y_test = data["y_test"]

feature_names = data["feature_names"]
class_names = data["class_names"]

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# ==========================================
# 3. CALCULATE TRAINING STATISTICS
# ==========================================

print("\nCalculating training mean and range...")

mean_values = np.mean(X_train, axis=0)

minimum_values = np.min(X_train, axis=0)

maximum_values = np.max(X_train, axis=0)

range_values = maximum_values - minimum_values

# Prevent division by zero for constant features
range_values[range_values == 0] = 1.0


# ==========================================
# 4. APPLY MEAN NORMALIZATION
# ==========================================

print("\nApplying mean normalization...")

X_train_normalized = (
    X_train - mean_values
) / range_values

X_test_normalized = (
    X_test - mean_values
) / range_values

X_train_normalized = X_train_normalized.astype(np.float32)

X_test_normalized = X_test_normalized.astype(np.float32)


# ==========================================
# 5. VERIFY NORMALIZED DATA
# ==========================================

print("\nChecking normalized data...")

print(
    "Training minimum:",
    np.min(X_train_normalized)
)

print(
    "Training maximum:",
    np.max(X_train_normalized)
)

print(
    "Training mean (first 5 features):",
    np.mean(X_train_normalized, axis=0)[:5]
)

print(
    "Training missing values:",
    np.isnan(X_train_normalized).sum()
)

print(
    "Testing missing values:",
    np.isnan(X_test_normalized).sum()
)

if not np.isfinite(X_train_normalized).all():
    raise ValueError("Invalid values in normalized training data.")

if not np.isfinite(X_test_normalized).all():
    raise ValueError("Invalid values in normalized testing data.")


# ==========================================
# 6. SAVE NORMALIZED DATA
# ==========================================

print("\nSaving normalized dataset...")

np.savez_compressed(
    OUTPUT_FILE,
    X_train=X_train_normalized,
    X_test=X_test_normalized,
    y_train=y_train,
    y_test=y_test,
    feature_names=feature_names,
    class_names=class_names,
    mean_values=mean_values,
    minimum_values=minimum_values,
    maximum_values=maximum_values
)

print("\n==========================================")
print("MEAN NORMALIZATION COMPLETED")
print("==========================================")

print("Training shape:", X_train_normalized.shape)
print("Testing shape:", X_test_normalized.shape)

print("\nSaved at:")
print(OUTPUT_FILE)
