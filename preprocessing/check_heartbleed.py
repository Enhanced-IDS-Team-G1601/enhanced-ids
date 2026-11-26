import pandas as pd

files = [
    "datasets/CICIDS-2017/processed/cicids2017_cleaned.csv",
    "datasets/CICIDS-2017/processed/cicids2017_final.csv"
]

for file in files:

    print("\nChecking:", file)

    count = 0

    for chunk in pd.read_csv(file, chunksize=100000):

        labels = (
            chunk["Label"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        count += (labels == "heartbleed").sum()

    print("Heartbleed records:", count)