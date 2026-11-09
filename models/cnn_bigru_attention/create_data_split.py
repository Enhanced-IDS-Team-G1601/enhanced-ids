import os
import json
import numpy as np

from sklearn.model_selection import train_test_split


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_FILE = os.path.join(
    BASE_DIR,
    "normalized_data",
    "cicids2017_normalized.npz"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "prepared_data"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42
VALIDATION_SIZE = 0.10


# ==========================================
# 2. LOAD TRAINING LABELS
# ==========================================

print("\nLoading normalized training data...")

data = np.load(DATA_FILE)

y_train = data["y_train"]

print("Training records:", len(y_train))

classes, counts = np.unique(
    y_train,
    return_counts=True
)

print("Number of classes:", len(classes))


# ==========================================
# 3. CREATE STRATIFIED SPLIT
# ==========================================

print("\nCreating shared training-validation split...")

all_indices = np.arange(len(y_train))

train_indices, val_indices = train_test_split(
    all_indices,
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_train
)


# ==========================================
# 4. VERIFY SPLIT
# ==========================================

print("\nSplit completed.")

print("Training records:", len(train_indices))
print("Validation records:", len(val_indices))

print("\nClass distribution:")

for class_id, count in zip(*np.unique(
    y_train[train_indices],
    return_counts=True
)):
    print(f"Class {class_id}: {count}")


# ==========================================
# 5. SAVE SPLIT INDICES
# ==========================================

split_file = os.path.join(
    OUTPUT_DIR,
    "cicids2017_train_val_indices.npz"
)

np.savez_compressed(
    split_file,
    train_indices=train_indices,
    val_indices=val_indices
)


# ==========================================
# 6. SAVE SPLIT INFORMATION
# ==========================================

split_info = {
    "random_state": RANDOM_STATE,
    "validation_size": VALIDATION_SIZE,
    "total_records": int(len(y_train)),
    "training_records": int(len(train_indices)),
    "validation_records": int(len(val_indices)),
    "number_of_classes": int(len(classes))
}

info_file = os.path.join(
    OUTPUT_DIR,
    "split_information.json"
)

with open(info_file, "w") as file:
    json.dump(
        split_info,
        file,
        indent=4
    )


# ==========================================
# 7. FINAL SUMMARY
# ==========================================

print("\n==========================================")
print("DATA SPLIT COMPLETED SUCCESSFULLY")
print("==========================================")

print("Saved indices:", split_file)
print("Saved information:", info_file)
