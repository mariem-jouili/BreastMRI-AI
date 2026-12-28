
from pathlib import Path
from collections import Counter

DATA_DIR = Path("data/raw")

for class_dir in sorted(DATA_DIR.iterdir()):

    if not class_dir.is_dir():
        continue

    images = sorted(class_dir.rglob("*.jpg"))

    print(f"\n=== {class_dir.name} ===")
    print(f"Nombre d'images : {len(images)}")

    depths = Counter(
        len(img.relative_to(class_dir).parts) - 1
        for img in images
    )

    print(f"Profondeur des dossiers : {dict(depths)}")

    print("Exemples de chemins :")

    for img in images[:10]:
        print(img.relative_to(class_dir))
