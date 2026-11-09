import pandas as pd
from pathlib import Path

BASE = Path("datasets/CICIDS-2017/processed")

TRAIN_FILE = BASE / "cicids2017_train.csv"
TEST_FILE = BASE / "cicids2017_test.csv"

TRAIN_OUTPUT = BASE / "cicids2017_train_imputed.csv"
TEST_OUTPUT = BASE / "cicids2017_test_imputed.csv"

CHUNK_SIZE = 100000

# Step 1: Calculate medians using training data only
print("Calculating training medians...")

train_missing = pd.read_csv(
    TRAIN_FILE,
    usecols=["Flow Bytes/s", "Flow Packets/s"]
)

medians = train_missing.median()

print("\nTraining medians:")
print(medians)

del train_missing

# Step 2: Impute training and testing datasets
def impute_file(input_file, output_file):

    first_chunk = True
    missing_before = 0
    missing_after = 0

    for chunk in pd.read_csv(
        input_file,
        chunksize=CHUNK_SIZE
    ):

        missing_before += chunk.isnull().sum().sum()

        chunk = chunk.fillna({
            "Flow Bytes/s": medians["Flow Bytes/s"],
            "Flow Packets/s": medians["Flow Packets/s"]
        })

        missing_after += chunk.isnull().sum().sum()

        chunk.to_csv(
            output_file,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False
        )

        first_chunk = False

    print(f"\nFile: {input_file.name}")
    print("Missing values before:", missing_before)
    print("Missing values after:", missing_after)


# Step 3: Process both datasets
print("\nImputing training data...")
impute_file(TRAIN_FILE, TRAIN_OUTPUT)

print("\nImputing testing data...")
impute_file(TEST_FILE, TEST_OUTPUT)

print("\nMISSING VALUE HANDLING COMPLETED")