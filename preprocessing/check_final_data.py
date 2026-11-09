import pandas as pd

FILE = "datasets/CICIDS-2017/processed/cicids2017_final.csv"

chunk_size = 100000

total_rows = 0
missing_counts = None
class_counts = {}

for chunk in pd.read_csv(FILE, chunksize=chunk_size):

    total_rows += len(chunk)

    if missing_counts is None:
        missing_counts = chunk.isnull().sum()
    else:
        missing_counts += chunk.isnull().sum()

    counts = chunk["Label"].value_counts()

    for label, count in counts.items():
        class_counts[label] = class_counts.get(label, 0) + count

print("\nTOTAL ROWS:", total_rows)

print("\nMISSING VALUES:")
print(missing_counts[missing_counts > 0])

print("\nCLASS DISTRIBUTION:")

for label, count in sorted(
    class_counts.items(),
    key=lambda x: x[1],
    reverse=True
):
    print(f"{label}: {count:,}")