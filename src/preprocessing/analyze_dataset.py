
from pathlib import Path
from PIL import Image
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "reports" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    DATA_DIR / "metadata.csv",
    dtype={"patient_candidate": str}
)

CLASSES = ["ACR2", "ACR3", "ACR4", "ACR5"]

records = []
invalid_images = []

print("=" * 60)
print("BREAST MRI - EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# 1. Image validation and characteristics

for index, row in enumerate(
    df.itertuples(index=False), start=1
):

    path = ROOT / row.image_path

    try:
        with Image.open(path) as img:

            width, height = img.size
            mode = img.mode
            image_format = img.format

            pixels = np.asarray(img.convert("L"))

            records.append({
                "image_path": row.image_path,
                "width": width,
                "height": height,
                "mode": mode,
                "format": image_format,
                "mean_intensity": float(pixels.mean()),
                "std_intensity": float(pixels.std()),
                "min_intensity": int(pixels.min()),
                "max_intensity": int(pixels.max())
            })

    except Exception as error:
        invalid_images.append({
            "image_path": row.image_path,
            "error": str(error)
        })

    if index % 1000 == 0:
        print(f"Processed: {index}/{len(df)}")

stats = pd.DataFrame(records)

if stats.empty:
    raise ValueError("No readable images found")

clean_df = df.merge(
    stats,
    on="image_path",
    how="inner"
)

clean_df.to_csv(
    DATA_DIR / "metadata_clean.csv",
    index=False
)

pd.DataFrame(
    invalid_images,
    columns=["image_path", "error"]
).to_csv(
    DATA_DIR / "invalid_images.csv",
    index=False
)

# 2. Summary

print("\nValid images:", len(clean_df))
print("Invalid images:", len(invalid_images))

print("\nImage dimensions:")
print(
    clean_df.groupby(["width", "height"])
    .size()
    .sort_values(ascending=False)
    .head(15)
)

print("\nImage modes:")
print(clean_df["mode"].value_counts())

print("\nImage formats:")
print(clean_df["format"].value_counts())

print("\nIntensity statistics:")
print(
    clean_df[
        ["mean_intensity", "std_intensity"]
    ].describe()
)

# 3. Class distribution

sns.set_theme(style="whitegrid")

plt.figure(figsize=(8, 5))

ax = sns.countplot(
    data=clean_df,
    x="class_name",
    order=CLASSES,
    hue="class_name",
    palette="Set2",
    legend=False
)

for container in ax.containers:
    ax.bar_label(container)

plt.title("MRI Images per ACR Class")
plt.xlabel("ACR Class")
plt.ylabel("Number of Images")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "class_distribution.png",
    dpi=200
)

plt.close()

# 4. Candidate ID distribution

patient_counts = (
    clean_df.groupby("class_name")
    ["patient_candidate"]
    .nunique()
    .reindex(CLASSES)
)

ax = patient_counts.plot(
    kind="bar",
    figsize=(8, 5),
    color="steelblue"
)

for container in ax.containers:
    ax.bar_label(container)

plt.title("Candidate IDs per ACR Class")
plt.xlabel("ACR Class")
plt.ylabel("Number of Candidate IDs")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "candidate_distribution.png",
    dpi=200
)

plt.close()

# 5. Representative image samples

fig, axes = plt.subplots(
    4, 4, figsize=(12, 12)
)

for i, class_name in enumerate(CLASSES):

    subset = clean_df[
        clean_df["class_name"] == class_name
    ]

    samples = subset.sample(
        n=min(4, len(subset)),
        random_state=42
    )

    for j in range(4):

        axes[i, j].axis("off")

        if j >= len(samples):
            continue

        row = samples.iloc[j]

        with Image.open(
            ROOT / row["image_path"]
        ) as img:

            axes[i, j].imshow(
                img.convert("L"),
                cmap="gray"
            )

        axes[i, j].set_title(class_name)

plt.suptitle("Breast MRI Image Samples")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "sample_images.png",
    dpi=150
)

plt.close()

# 6. Image intensity distribution

plt.figure(figsize=(10, 5))

sns.histplot(
    data=clean_df,
    x="mean_intensity",
    hue="class_name",
    bins=40,
    element="step",
    common_norm=False
)

plt.title("Mean Intensity Distribution")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "intensity_distribution.png",
    dpi=200
)

plt.close()

# 7. Acquisition distribution

plt.figure(figsize=(10, 5))

sns.countplot(
    data=clean_df,
    x="acquisition",
    hue="class_name",
    order=sorted(
        clean_df["acquisition"].unique()
    )
)

plt.title("Acquisition Distribution")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "acquisition_distribution.png",
    dpi=200
)

plt.close()

print("\nMetadata saved successfully.")
print("All EDA figures saved successfully.")
print("=" * 60)
print("EDA COMPLETED")
print("=" * 60)
