
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "data/processed/metadata_clean.csv"
)

OUTPUT_DIR = ROOT / "data/splits"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
CLASSES = ["ACR2", "ACR3", "ACR4", "ACR5"]

df = pd.read_csv(
    INPUT_FILE,
    dtype={"patient_candidate": str}
)

# Provisional patient grouping
df["patient_id"] = (
    df["patient_candidate"]
    .str.lower()
    .str.replace(r"[dg]$", "", regex=True)
)

print("=" * 60)
print("GROUP-AWARE DATASET SPLITTING")
print("=" * 60)

print("Total images:", len(df))

print(
    "Provisional patient groups:",
    df["patient_id"].nunique()
)

print("\nGroups per class:")

print(
    df.groupby("class_name")
    ["patient_id"].nunique()
)

# Search for a balanced group-aware split

global_dist = (
    df["class_name"]
    .value_counts(normalize=True)
    .reindex(CLASSES, fill_value=0)
)

best_score = float("inf")
best_split = None

targets = [0.70, 0.15, 0.15]

for seed in range(SEED, SEED + 500):

    splitter = GroupShuffleSplit(
        n_splits=1,
        train_size=0.70,
        random_state=seed
    )

    train_idx, temp_idx = next(
        splitter.split(
            df,
            groups=df["patient_id"]
        )
    )

    train = df.iloc[train_idx].copy()
    temp = df.iloc[temp_idx].copy()

    if temp["patient_id"].nunique() < 2:
        continue

    splitter2 = GroupShuffleSplit(
        n_splits=1,
        train_size=0.50,
        random_state=seed
    )

    val_idx, test_idx = next(
        splitter2.split(
            temp,
            groups=temp["patient_id"]
        )
    )

    val = temp.iloc[val_idx].copy()
    test = temp.iloc[test_idx].copy()

    subsets = [train, val, test]

    # Require all classes in every split
    if any(
        subset["class_name"].nunique() != 4
        for subset in subsets
    ):
        continue

    score = 0.0

    for subset, target in zip(
        subsets, targets
    ):

        dist = (
            subset["class_name"]
            .value_counts(normalize=True)
            .reindex(CLASSES, fill_value=0)
        )

        score += np.abs(
            dist - global_dist
        ).sum()

        score += 2 * abs(
            len(subset) / len(df) - target
        )

    if score < best_score:

        best_score = score

        best_split = (
            train, val, test, seed
        )

if best_split is None:
    raise ValueError(
        "No valid group-aware split found"
    )

train, val, test, best_seed = best_split

# Verify group separation

train_patients = set(train["patient_id"])
val_patients = set(val["patient_id"])
test_patients = set(test["patient_id"])

assert train_patients.isdisjoint(val_patients)
assert train_patients.isdisjoint(test_patients)
assert val_patients.isdisjoint(test_patients)

assert len(train) + len(val) + len(test) == len(df)

print("\nGroup overlap: 0")
print("Selected seed:", best_seed)

# Save datasets

for name, subset in [
    ("train", train),
    ("validation", val),
    ("test", test)
]:

    subset["split"] = name

    subset.to_csv(
        OUTPUT_DIR / f"{name}.csv",
        index=False
    )

    print(f"\n=== {name.upper()} ===")

    print("Images:", len(subset))

    print(
        "Percentage:",
        round(len(subset) / len(df) * 100, 2)
    )

    print(
        "Groups:",
        subset["patient_id"].nunique()
    )

    print("Class distribution:")

    print(
        subset["class_name"]
        .value_counts()
        .reindex(CLASSES)
    )

all_splits = pd.concat(
    [train, val, test],
    ignore_index=True
)

all_splits.to_csv(
    OUTPUT_DIR / "all_splits.csv",
    index=False
)

print("\nAll splits saved successfully.")
print("WARNING: Patient grouping is provisional.")
print("=" * 60)
