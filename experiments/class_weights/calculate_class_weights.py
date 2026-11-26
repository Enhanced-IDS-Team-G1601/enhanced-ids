import pandas as pd
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

TRAIN_FILE = (
    "datasets/CICIDS-2017/processed/"
    "cicids2017_train_imputed.csv"
)

print("Loading training labels...")

df = pd.read_csv(
    TRAIN_FILE,
    usecols=["Label"]
)

y = df["Label"]

classes = np.unique(y)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y
)

print("\nCLASS WEIGHTS")
print("=" * 50)

for label, weight in zip(classes, weights):
    count = (y == label).sum()

    print(
        f"{label:30s} "
        f"Count: {count:10,} "
        f"Weight: {weight:.4f}"
    )

print("\nTotal classes:", len(classes))
print("Class-weight calculation completed.")