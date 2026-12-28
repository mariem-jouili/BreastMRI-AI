
from pathlib import Path
from collections import Counter

# Dataset path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw"

EXPECTED_CLASSES = ["ACR2", "ACR3", "ACR4", "ACR5"]

print("=" * 50)
print("BREAST MRI - DATASET INSPECTION")
print("=" * 50)

if not DATA_DIR.exists():
    raise FileNotFoundError("Dataset directory not found")

total_files = 0

for class_name in EXPECTED_CLASSES:

    class_dir = DATA_DIR / class_name

    print(f"\nClass: {class_name}")

    if not class_dir.exists():
        print("WARNING: Missing class directory")
        continue

    files = [
        f for f in class_dir.rglob("*")
        if f.is_file()
    ]

    subfolders = [
        d for d in class_dir.iterdir()
        if d.is_dir()
    ]

    extensions = Counter(
        f.suffix.lower() or "no_extension"
        for f in files
    )

    total_files += len(files)

    print(f"Total files: {len(files)}")
    print(f"Direct subfolders: {len(subfolders)}")
    print(f"File formats: {dict(extensions)}")

print("\n" + "=" * 50)
print(f"Total dataset files: {total_files}")
print("=" * 50)
