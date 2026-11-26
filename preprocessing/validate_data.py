import pandas as pd
import numpy as np
import os
import sqlite3
import hashlib

# File paths
INPUT_PATH = "datasets/CICIDS-2017/processed/cicids2017_cleaned.csv"
REPORT_PATH = "results/cicids_validation.txt"
DB_PATH = "results/duplicate_check.db"

CHUNK_SIZE = 100000

print("=" * 60)
print("       CICIDS2017 DATASET VALIDATION")
print("=" * 60)

# Create results directory
os.makedirs("results", exist_ok=True)

# Track validation information
total_rows = 0
missing_counts = {}
constant_values = {}
duplicate_columns = []
class_counts = {}

# SQLite database for checking duplicate rows
conn = sqlite3.connect(DB_PATH)

conn.execute("""
    CREATE TABLE IF NOT EXISTS row_hashes (
        hash TEXT PRIMARY KEY
    )
""")

# Read first chunk to identify columns
reader = pd.read_csv(
    INPUT_PATH,
    chunksize=CHUNK_SIZE,
    low_memory=False
)

first_chunk = next(reader)
columns = list(first_chunk.columns)

# Initialize constant feature tracking
for col in columns:
    constant_values[col] = {
        "first_value": None,
        "initialized": False,
        "constant": True
    }

# Initialize missing counts
for col in columns:
    missing_counts[col] = 0

# Initialize duplicate column fingerprints
fingerprints = {col: hashlib.sha256() for col in columns}

# Process dataset in chunks
def process_chunk(chunk):

    global total_rows

    total_rows += len(chunk)

    # Count missing values
    for col in columns:
        missing_counts[col] += int(chunk[col].isna().sum())

    # Check constant features
    for col in columns:

        values = chunk[col].dropna()

        if len(values) == 0:
            continue

        first = constant_values[col]

        if not first["initialized"]:
            first["first_value"] = values.iloc[0]
            first["initialized"] = True

        if values.nunique() > 1:
            first["constant"] = False

        if not values.eq(first["first_value"]).all():
            first["constant"] = False

    # Check duplicate columns using hashes
    for col in columns:
        hashed = pd.util.hash_pandas_object(
            chunk[col], index=False
        ).values

        fingerprints[col].update(hashed.tobytes())

    # Count attack classes
    labels = chunk["Label"].value_counts()

    for label, count in labels.items():
        class_counts[label] = (
            class_counts.get(label, 0) + int(count)
        )

    # Check duplicate rows using SQLite
    row_hashes = pd.util.hash_pandas_object(
        chunk, index=False
    )

    hashes = [
        (f"{value:016x}",)
        for value in row_hashes
    ]

    before = conn.total_changes

    conn.executemany(
        "INSERT OR IGNORE INTO row_hashes VALUES (?)",
        hashes
    )

    inserted = conn.total_changes - before

    duplicate_count = len(chunk) - inserted

    return duplicate_count


# Process first chunk
duplicate_rows = process_chunk(first_chunk)

# Process remaining chunks
for chunk in reader:

    count = process_chunk(chunk)

    duplicate_rows += count

    print("Rows checked:", f"{total_rows:,}")

conn.commit()

# Identify duplicate columns
for i, col1 in enumerate(columns):

    for col2 in columns[i + 1:]:

        if fingerprints[col1].digest() == fingerprints[col2].digest():
            duplicate_columns.append((col1, col2))

# Identify constant features
constant_features = []

for col, info in constant_values.items():

    if info["constant"]:
        constant_features.append(col)

# Generate report
with open(REPORT_PATH, "w", encoding="utf-8") as report:

    report.write("CICIDS2017 VALIDATION REPORT\n")
    report.write("=" * 50 + "\n")

    report.write(f"Total records: {total_rows:,}\n")
    report.write(f"Total columns: {len(columns)}\n")

    report.write("\nDUPLICATE ROWS\n")

    report.write(f"Duplicate rows: {duplicate_rows:,}\n")

    report.write("\nDUPLICATE COLUMNS\n")

    for col1, col2 in duplicate_columns:
        report.write(f"{col1} == {col2}\n")

    if not duplicate_columns:
        report.write("No duplicate columns found.\n")

    report.write("\nCONSTANT FEATURES\n")

    for col in constant_features:
        report.write(f"{col}\n")

    if not constant_features:
        report.write("No constant features found.\n")

    report.write("\nMISSING VALUES\n")

    for col, count in missing_counts.items():

        if count > 0:
            report.write(f"{col}: {count:,}\n")

    report.write("\nCLASS DISTRIBUTION\n")

    for label, count in sorted(class_counts.items()):
        report.write(f"{label}: {count:,}\n")

# Close database
conn.close()

# Delete temporary database
if os.path.exists(DB_PATH):
    os.remove(DB_PATH)

print("\n" + "=" * 60)
print("VALIDATION COMPLETED")
print("=" * 60)

print("Total records:", f"{total_rows:,}")
print("Duplicate rows:", f"{duplicate_rows:,}")
print("Duplicate columns:", len(duplicate_columns))
print("Constant features:", len(constant_features))

print("\nDuplicate columns:")
print(duplicate_columns)

print("\nConstant features:")
print(constant_features)

print("\nReport saved:", REPORT_PATH)