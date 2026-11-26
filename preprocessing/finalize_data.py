import sys
import sqlite3
from pathlib import Path
from collections import Counter

import pandas as pd
import numpy as np


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT / "datasets" / "CICIDS-2017" /
    "processed" / "cicids2017_cleaned.csv"
)

OUTPUT_FILE = (
    ROOT / "datasets" / "CICIDS-2017" /
    "processed" / "cicids2017_final.csv"
)

REPORT_FILE = ROOT / "results" / "cicids_finalization.txt"

DATABASE_FILE = ROOT / "results" / "cicids_dedup_temp.sqlite"

CHUNK_SIZE = 100_000

LABEL_COLUMN = "Label"


# --------------------------------------------------
# CONSTANT FEATURES FOUND IN VALIDATION
# --------------------------------------------------

CONSTANT_CANDIDATES = [
    "Bwd PSH Flags",
    "Bwd URG Flags",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate"
]


# --------------------------------------------------
# DUPLICATE COLUMN CANDIDATES
# These will only be removed if equality is verified.
# --------------------------------------------------

DUPLICATE_COLUMN_CANDIDATES = [
    ("Total Fwd Packets", "Subflow Fwd Packets"),
    ("Total Backward Packets", "Subflow Bwd Packets"),
    ("Fwd PSH Flags", "SYN Flag Count"),
    ("Fwd URG Flags", "CWE Flag Count"),
    ("Fwd Header Length", "Fwd Header Length.1")
]


# For verified duplicate pairs, keep the first feature
# listed below and remove the second.

DROP_IF_IDENTICAL = {
    "Subflow Fwd Packets",
    "Subflow Bwd Packets",
    "Fwd PSH Flags",
    "Fwd URG Flags",
    "Fwd Header Length.1"
}


# --------------------------------------------------
# HELPER: READ AND STANDARDIZE A CHUNK
# --------------------------------------------------

def read_chunk(chunk):

    chunk.columns = chunk.columns.str.strip()

    if LABEL_COLUMN not in chunk.columns:
        raise ValueError("Label column not found.")

    # Keep labels as strings.
    chunk[LABEL_COLUMN] = chunk[LABEL_COLUMN].astype("string")

    # Convert every feature to float64.
    # This keeps hashing consistent between chunks.
    feature_columns = [
        col for col in chunk.columns
        if col != LABEL_COLUMN
    ]

    for col in feature_columns:
        chunk[col] = pd.to_numeric(
            chunk[col],
            errors="coerce"
        ).astype("float64")

    return chunk


# --------------------------------------------------
# STEP 1: VERIFY CONSTANT AND DUPLICATE COLUMNS
# --------------------------------------------------

def inspect_features():

    print("\nSTEP 1: Verifying features...")

    constant_status = {
        col: True for col in CONSTANT_CANDIDATES
    }

    duplicate_status = {
        pair: True for pair in DUPLICATE_COLUMN_CANDIDATES
    }

    first_values = {}
    checked_rows = 0

    for chunk in pd.read_csv(
        INPUT_FILE,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):

        chunk = read_chunk(chunk)
        checked_rows += len(chunk)

        # Verify constant columns.
        for col in CONSTANT_CANDIDATES:

            if col not in chunk.columns:
                constant_status[col] = False
                continue

            values = chunk[col].dropna()

            if len(values) == 0:
                continue

            if col not in first_values:
                first_values[col] = values.iloc[0]

            if not values.eq(first_values[col]).all():
                constant_status[col] = False

        # Verify duplicate column pairs.
        for first, second in DUPLICATE_COLUMN_CANDIDATES:

            if first not in chunk.columns or second not in chunk.columns:
                duplicate_status[(first, second)] = False
                continue

            a = chunk[first]
            b = chunk[second]

            equal = (
                a.eq(b) |
                (a.isna() & b.isna())
            ).all()

            if not equal:
                duplicate_status[(first, second)] = False

    verified_constants = [
        col for col, is_constant in constant_status.items()
        if is_constant and col in first_values
    ]

    verified_duplicate_pairs = [
        pair for pair, is_equal in duplicate_status.items()
        if is_equal
    ]

    print("Rows inspected:", checked_rows)

    print("\nVerified constant features:")
    print(verified_constants)

    print("\nVerified duplicate column pairs:")
    print(verified_duplicate_pairs)

    # Remove only the selected columns from verified pairs.
    columns_to_drop = set(verified_constants)

    for first, second in verified_duplicate_pairs:

        if second in DROP_IF_IDENTICAL:
            columns_to_drop.add(second)

    return verified_constants, verified_duplicate_pairs, columns_to_drop


# --------------------------------------------------
# STEP 2: REMOVE DUPLICATE ROWS
# --------------------------------------------------

def remove_duplicate_rows(columns_to_drop):

    print("\nSTEP 2: Removing duplicate rows...")

    # Start with a fresh output file and database.
    if OUTPUT_FILE.exists():
        OUTPUT_FILE.unlink()

    if DATABASE_FILE.exists():
        DATABASE_FILE.unlink()

    conn = sqlite3.connect(DATABASE_FILE)

    conn.execute("""
        CREATE TABLE seen (
            hash TEXT PRIMARY KEY
        )
    """)

    conn.execute("""
        CREATE TEMP TABLE current (
            hash TEXT PRIMARY KEY,
            row_idx INTEGER NOT NULL
        )
    """)

    total_rows = 0
    retained_rows = 0
    duplicate_rows = 0

    before_counts = Counter()
    after_counts = Counter()

    first_output_chunk = True

    try:

        for chunk_number, chunk in enumerate(
            pd.read_csv(
                INPUT_FILE,
                chunksize=CHUNK_SIZE,
                low_memory=False
            ),
            start=1
        ):

            chunk = read_chunk(chunk)

            total_rows += len(chunk)

            # Count original labels.
            before_counts.update(
                chunk[LABEL_COLUMN].dropna().tolist()
            )

            # Remove verified constant and duplicate columns.
            chunk = chunk.drop(
                columns=[
                    col for col in columns_to_drop
                    if col in chunk.columns
                ],
                errors="ignore"
            )

            # Generate a hash for every complete row.
            # Label is included, so different labels are preserved.
            hashes = pd.util.hash_pandas_object(
                chunk,
                index=False
            )

            hash_strings = [
                format(int(value), "016x")
                for value in hashes
            ]

            # Prepare current chunk's unique hashes.
            conn.execute("DELETE FROM current")

            conn.executemany(
                """
                INSERT OR IGNORE INTO current(hash, row_idx)
                VALUES (?, ?)
                """,
                (
                    (value, index)
                    for index, value in enumerate(hash_strings)
                )
            )

            # Find rows whose hashes have not appeared before.
            new_indices = [
                row[0]
                for row in conn.execute("""
                    SELECT current.row_idx
                    FROM current
                    LEFT JOIN seen
                    ON current.hash = seen.hash
                    WHERE seen.hash IS NULL
                    ORDER BY current.row_idx
                """)
            ]

            # Save the new hashes globally.
            conn.execute("""
                INSERT OR IGNORE INTO seen(hash)
                SELECT hash FROM current
            """)

            # Count duplicates, including duplicates within this chunk.
            duplicate_rows += len(chunk) - len(new_indices)

            # Keep only the first occurrence of each row.
            final_chunk = chunk.iloc[new_indices]

            # Save retained data.
            final_chunk.to_csv(
                OUTPUT_FILE,
                mode="w" if first_output_chunk else "a",
                header=first_output_chunk,
                index=False
            )

            first_output_chunk = False

            retained_rows += len(final_chunk)

            after_counts.update(
                final_chunk[LABEL_COLUMN].dropna().tolist()
            )

            conn.commit()

            print(
                f"Processed chunk {chunk_number} | "
                f"Rows: {total_rows:,} | "
                f"Retained: {retained_rows:,} | "
                f"Duplicates: {duplicate_rows:,}"
            )

    finally:
        conn.close()

    if first_output_chunk:
        raise RuntimeError("No data was written to the output file.")

    return (
        total_rows,
        retained_rows,
        duplicate_rows,
        before_counts,
        after_counts
    )


# --------------------------------------------------
# STEP 3: SAVE FINAL REPORT
# --------------------------------------------------

def save_report(
    constants,
    duplicate_pairs,
    columns_to_drop,
    total_rows,
    retained_rows,
    duplicate_rows,
    before_counts,
    after_counts
):

    OUTPUT_COLUMNS = pd.read_csv(
        OUTPUT_FILE,
        nrows=0
    ).columns.tolist()

    report = []

    report.append("CICIDS2017 FINALIZATION REPORT")
    report.append("=" * 55)

    report.append(f"Original rows: {total_rows:,}")
    report.append(f"Final rows: {retained_rows:,}")
    report.append(f"Duplicate rows removed: {duplicate_rows:,}")

    report.append(
        f"Duplicate percentage: "
        f"{(duplicate_rows / total_rows * 100):.4f}%"
    )

    report.append("")
    report.append("VERIFIED CONSTANT FEATURES")
    report.extend(constants)

    report.append("")
    report.append("VERIFIED DUPLICATE COLUMN PAIRS")

    for first, second in duplicate_pairs:
        report.append(f"{first} == {second}")

    report.append("")
    report.append("REMOVED COLUMNS")
    report.extend(sorted(columns_to_drop))

    report.append("")
    report.append("FINAL FEATURE COUNT")
    report.append(
        f"Total columns: {len(OUTPUT_COLUMNS)}"
    )
    report.append(
        f"Input features: {len(OUTPUT_COLUMNS) - 1}"
    )

    report.append("")
    report.append("CLASS DISTRIBUTION BEFORE DEDUPLICATION")

    for label, count in before_counts.most_common():
        report.append(f"{label}: {count:,}")

    report.append("")
    report.append("CLASS DISTRIBUTION AFTER DEDUPLICATION")

    for label, count in after_counts.most_common():
        report.append(f"{label}: {count:,}")

    report.append("")
    report.append("FINAL DATASET")
    report.append(str(OUTPUT_FILE))

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_FILE.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\nReport saved:", REPORT_FILE)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 55)
    print("CICIDS2017 FINALIZATION")
    print("=" * 55)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {INPUT_FILE}"
        )

    # First pass: verify features.
    constants, duplicate_pairs, columns_to_drop = (
        inspect_features()
    )

    print("\nColumns selected for removal:")
    print(sorted(columns_to_drop))

    # Second pass: remove duplicates and save final data.
    (
        total_rows,
        retained_rows,
        duplicate_rows,
        before_counts,
        after_counts
    ) = remove_duplicate_rows(columns_to_drop)

    # Save report.
    save_report(
        constants,
        duplicate_pairs,
        columns_to_drop,
        total_rows,
        retained_rows,
        duplicate_rows,
        before_counts,
        after_counts
    )

    print("\n" + "=" * 55)
    print("FINALIZATION COMPLETED")
    print("=" * 55)

    print("Original rows:", f"{total_rows:,}")
    print("Final rows:", f"{retained_rows:,}")
    print("Duplicates removed:", f"{duplicate_rows:,}")
    print("Final dataset:", OUTPUT_FILE)


if __name__ == "__main__":
    main()