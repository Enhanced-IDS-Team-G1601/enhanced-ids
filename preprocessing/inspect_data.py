import pandas as pd
import numpy as np
import glob
import os
from collections import Counter
import sys

# Fix Windows terminal encoding
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Dataset folder
DATA_PATH = "datasets/CICIDS-2017/raw/*.csv"

# Read large CSV files in chunks
CHUNK_SIZE = 200000

files = glob.glob(DATA_PATH)

if not files:
    print("ERROR: No CSV files found!")
    print("Check your CICIDS-2017/raw folder.")
    exit()

print("=" * 60)
print("       CICIDS2017 DATASET INSPECTION")
print("=" * 60)

print("\nNumber of CSV files:", len(files))

total_rows = 0
class_counts = Counter()
missing_counts = Counter()
infinite_counts = Counter()
column_names = set()

for file in files:

    print("\n" + "-" * 60)
    print("File:", os.path.basename(file))
    print("-" * 60)

    file_rows = 0

    for chunk in pd.read_csv(
        file,
        chunksize=CHUNK_SIZE,
        encoding="utf-8",
        encoding_errors="replace",
        low_memory=False
    ):

        # Clean column names
        chunk.columns = chunk.columns.str.strip()

        column_names.update(chunk.columns)

        # Find label column
        label_col = next(
            (col for col in chunk.columns
             if col.lower() == "label"),
            None
        )

        if label_col is None:
            raise ValueError(f"Label column missing in {file}")

        # Count rows
        file_rows += len(chunk)

        # Count attack classes
        labels = chunk[label_col].astype(str).str.strip()

        class_counts.update(labels.value_counts().to_dict())

        # Count missing values
        missing_counts.update(chunk.isnull().sum().to_dict())

        # Count infinite values in numeric columns
        numeric_data = chunk.select_dtypes(include=np.number)

        inf_counts = np.isinf(numeric_data).sum()

        infinite_counts.update(inf_counts.to_dict())

    total_rows += file_rows

    print("Total rows:", file_rows)

# Final report
print("\n\n" + "=" * 60)
print("             FINAL DATASET SUMMARY")
print("=" * 60)

print("\nTotal CSV files:", len(files))
print("Total records:", f"{total_rows:,}")
print("Total columns:", len(column_names))

print("\n1. CLASS DISTRIBUTION")
print("-" * 40)

for label, count in class_counts.most_common():
    percentage = (count / total_rows) * 100

    print(f"{label:35s} {count:12,} ({percentage:.4f}%)")

print("\nNumber of classes:", len(class_counts))

print("\n2. MISSING VALUES")
print("-" * 40)

for col, count in missing_counts.items():

    if count > 0:
        print(f"{col}: {count:,}")

if sum(missing_counts.values()) == 0:
    print("No missing values found.")

print("\n3. INFINITE VALUES")
print("-" * 40)

found_inf = False

for col, count in infinite_counts.items():

    if count > 0:
        print(f"{col}: {count:,}")
        found_inf = True

if not found_inf:
    print("No infinite values found.")

print("\n4. COLUMN NAMES")
print("-" * 40)

for col in sorted(column_names):
    print(col)

print("\n" + "=" * 60)
print("          INSPECTION COMPLETED")
print("=" * 60)