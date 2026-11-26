import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

# Paths
INPUT_FILE = Path(
    "datasets/CICIDS-2017/processed/cicids2017_final.csv"
)

OUTPUT_DIR = Path(
    "datasets/CICIDS-2017/processed"
)

# Load final dataset
print("Loading final dataset...")

df = pd.read_csv(INPUT_FILE)

print("Total records:", len(df))
print("Total columns:", len(df.columns))

# Separate features and target
X = df.drop(columns=["Label"])
y = df["Label"]

# Stratified 80:20 split
print("\nPerforming stratified train-test split...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Save training data
train_data = X_train.copy()
train_data["Label"] = y_train

train_data.to_csv(
    OUTPUT_DIR / "cicids2017_train.csv",
    index=False
)

# Save testing data
test_data = X_test.copy()
test_data["Label"] = y_test

test_data.to_csv(
    OUTPUT_DIR / "cicids2017_test.csv",
    index=False
)

# Display results
print("\nSPLIT COMPLETED")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting class distribution:")
print(y_test.value_counts().sort_index())

print("\nFiles saved successfully.")