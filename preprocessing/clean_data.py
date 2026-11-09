import pandas as pd
import numpy as np
import glob
import os
from collections import Counter

# Dataset paths
INPUT_PATH = "datasets/CICIDS-2017/raw/*.csv"
OUTPUT_PATH = "datasets/CICIDS-2017/processed/cicids2017_cleaned.csv"

CHUNK_SIZE = 200000

# Find all CSV files
files = sorted(glob.glob(INPUT_PATH))

if not files:
    raise FileNotFoundError("No CICIDS2017 CSV files found!")

print("=" * 60)
print("       CICIDS2017 DATA CLEANING")
print("=" * 60)

total_rows = 0
total_missing = Counter()
total_inf = Counter()
class_counts = Counter()

first_file = True
expected_columns = None

# Process each CSV file
for file in files:

    print("\nProcessing:", os.path.basename(file))

    for chunk in pd.read_csv(
        file,
        chunksize=CHUNK_SIZE,
        encoding="utf-8",
        encoding_errors="replace",
        low_memory=False
    ):

        # 1. Clean column names
        chunk.columns = chunk.columns.str.strip()

        # Check column consistency
        if expected_columns is None:
            expected_columns = list(chunk.columns)
        elif list(chunk.columns) != expected_columns:
            raise ValueError(
                f"Column mismatch found in {file}"
            )

        # 2. Find label column
        label_col = next(
            (c for c in chunk.columns if c.lower() == "label"),
            None
        )

        if label_col is None:
            raise ValueError("Label column not found!")

        # 3. Clean attack labels
        labels = chunk[label_col].astype(str).str.strip()

        labels = labels.str.replace(
            "∩┐╜", "-", regex=False
        )

        labels = labels.str.replace(
            "�", "-", regex=False
        )

        # Standardize Web Attack labels
        labels = labels.str.replace(
            r"(?i)web attack\s*[-–—]*\s*brute force",
            "Web Attack - Brute Force",
            regex=True
        )

        labels = labels.str.replace(
            r"(?i)web attack\s*[-–—]*\s*xss",
            "Web Attack - XSS",
            regex=True
        )

        labels = labels.str.replace(
            r"(?i)web attack\s*[-–—]*\s*sql injection",
            "Web Attack - Sql Injection",
            regex=True
        )

        chunk[label_col] = labels

        # 4. Convert feature columns to numeric
        feature_cols = [
            c for c in chunk.columns if c != label_col
        ]

        for col in feature_cols:
            chunk[col] = pd.to_numeric(
                chunk[col], errors="coerce"
            )

        # 5. Replace infinite values with NaN
        numeric_cols = chunk.select_dtypes(
            include=np.number
        ).columns

        inf_mask = np.isinf(chunk[numeric_cols])

        for col in numeric_cols:
            total_inf[col] += int(inf_mask[col].sum())

        chunk[numeric_cols] = chunk[numeric_cols].replace(
            [np.inf, -np.inf], np.nan
        )

        # 6. Count missing values
        for col, count in chunk.isna().sum().items():
            total_missing[col] += int(count)

        # 7. Count classes
        class_counts.update(
            chunk[label_col].value_counts().to_dict()
        )

        # 8. Save cleaned chunk
        os.makedirs(
            os.path.dirname(OUTPUT_PATH),
            exist_ok=True
        )

        chunk.to_csv(
            OUTPUT_PATH,
            mode="w" if first_file else "a",
            header=first_file,
            index=False
        )

        first_file = False
        total_rows += len(chunk)

        print("Rows processed:", f"{total_rows:,}")

# Final report
print("\n" + "=" * 60)
print("             CLEANING SUMMARY")
print("=" * 60)

print("Total files:", len(files))
print("Total records:", f"{total_rows:,}")
print("Total columns:", len(expected_columns))

print("\nClass distribution:")

for label, count in class_counts.most_common():
    print(f"{label}: {count:,}")

print("\nInfinite values replaced:")

for col, count in total_inf.items():
    if count:
        print(f"{col}: {count:,}")

print("\nMissing values remaining:")

for col, count in total_missing.items():
    if count:
        print(f"{col}: {count:,}")

print("\nCleaned dataset saved at:")
print(OUTPUT_PATH)

print("\nDATA CLEANING COMPLETED!")