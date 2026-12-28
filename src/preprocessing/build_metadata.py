
from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["ACR2", "ACR3", "ACR4", "ACR5"]

LABEL_MAP = {
    "ACR2": 0,
    "ACR3": 1,
    "ACR4": 2,
    "ACR5": 3
}

pattern = re.compile(
    r"^(ACR[2-5])_([^_]+)_(W\d+)_(\d+)$",
    re.IGNORECASE
)

records = []
invalid_files = []

for class_name in CLASSES:

    class_dir = DATA_DIR / class_name

    for image_path in sorted(class_dir.rglob("*.jpg")):

        match = pattern.fullmatch(image_path.stem)

        if not match:
            invalid_files.append(image_path)
            continue

        acr, patient_candidate, acquisition, image_id = match.groups()

        if acr.upper() != class_name:
            invalid_files.append(image_path)
            continue

        records.append({
            "image_path": image_path.relative_to(ROOT).as_posix(),
            "class_name": class_name,
            "label": LABEL_MAP[class_name],
            "patient_candidate": patient_candidate.lower(),
            "acquisition": acquisition.upper(),
            "image_id": int(image_id)
        })

df = pd.DataFrame(records)

if df.empty:
    raise ValueError("No valid images found")

print("=" * 60)
print("DATASET METADATA")
print("=" * 60)

print(f"Valid filenames: {len(df)}")
print(f"Invalid filenames: {len(invalid_files)}")

print("\nImages per class:")
print(df.groupby("class_name").size())

print("\nCandidate patient IDs per class:")
print(
    df.groupby("class_name")["patient_candidate"]
    .nunique()
)

print("\nTotal unique candidate IDs:")
print(df["patient_candidate"].nunique())

print("\nAcquisition distribution:")
print(df["acquisition"].value_counts())

# Check IDs shared across classes
shared = (
    df.groupby("patient_candidate")["class_name"]
    .nunique()
)

shared = shared[shared > 1]

print("\nCandidate IDs shared across classes:")
print(len(shared))

# Check suffix patterns
suffix_counts = (
    df["patient_candidate"]
    .drop_duplicates()
    .str.extract(r"([a-z]+)$")[0]
    .fillna("no_suffix")
    .value_counts()
)

print("\nCandidate ID suffix distribution:")
print(suffix_counts)

print("\nDuplicate metadata rows:")
print(df.duplicated(
    subset=[
        "class_name",
        "patient_candidate",
        "acquisition",
        "image_id"
    ]
).sum())

output_path = OUTPUT_DIR / "metadata.csv"

df.to_csv(output_path, index=False)

if invalid_files:
    pd.DataFrame({
        "path": [
            p.relative_to(ROOT).as_posix()
            for p in invalid_files
        ]
    }).to_csv(
        OUTPUT_DIR / "invalid_filenames.csv",
        index=False
    )

print(f"\nMetadata saved: {output_path}")
print("=" * 60)
