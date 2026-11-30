
from pathlib import Path
from collections import Counter
import random
import csv

import matplotlib.pyplot as plt
from PIL import Image

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = (
    PROJECT_ROOT / "data" / "processed" /
    "official_benchmark"
)

MANIFEST_PATH = DATA_DIR / "extraction_manifest.csv"

REPORT_DIR = PROJECT_ROOT / "reports" / "eda"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
SAMPLE_COUNT = 12

random.seed(RANDOM_SEED)

# --------------------------------------------------
# 2. LOAD DATASET MANIFEST
# --------------------------------------------------

with open(MANIFEST_PATH, "r", encoding="utf-8") as file:
    records = list(csv.DictReader(file))

train_counts = Counter()
test_counts = Counter()

for record in records:
    if record["split"] == "train":
        train_counts[record["class"]] += 1
    elif record["split"] == "test":
        test_counts[record["class"]] += 1

classes = sorted(train_counts.keys())

print("\n========== DATASET OVERVIEW ==========")
print("Total images:", len(records))
print("Training images:", sum(train_counts.values()))
print("Testing images:", sum(test_counts.values()))
print("Number of classes:", len(classes))

# --------------------------------------------------
# 3. CLASS DISTRIBUTION
# --------------------------------------------------

print("\n========== CLASS DISTRIBUTION ==========")

for class_name in classes:
    print(
        f"{class_name}: "
        f"Train = {train_counts[class_name]}, "
        f"Test = {test_counts[class_name]}"
    )

# --------------------------------------------------
# 4. CLASS IMBALANCE ANALYSIS
# --------------------------------------------------

max_class = max(train_counts, key=train_counts.get)
min_class = min(train_counts, key=train_counts.get)

max_count = train_counts[max_class]
min_count = train_counts[min_class]

imbalance_ratio = max_count / min_count

print("\n========== CLASS IMBALANCE ==========")

print("Largest class:", max_class, "-", max_count)
print("Smallest class:", min_class, "-", min_count)

print(f"Imbalance ratio: {imbalance_ratio:.2f}:1")

# --------------------------------------------------
# 5. PLOT TRAINING CLASS DISTRIBUTION
# --------------------------------------------------

sorted_classes = sorted(
    train_counts,
    key=train_counts.get,
    reverse=True
)

values = [train_counts[name] for name in sorted_classes]

plt.figure(figsize=(16, 9))

plt.barh(sorted_classes[::-1], values[::-1])

plt.title("PlantVillage Training Class Distribution")
plt.xlabel("Number of Images")
plt.ylabel("Disease Class")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "training_class_distribution.png",
    dpi=200
)

plt.show()

# --------------------------------------------------
# 6. PLOT TRAINING VS TESTING DISTRIBUTION
# --------------------------------------------------

positions = list(range(len(classes)))
width = 0.4

plt.figure(figsize=(19, 9))

plt.bar(
    [p - width / 2 for p in positions],
    [train_counts[c] for c in classes],
    width,
    label="Training"
)

plt.bar(
    [p + width / 2 for p in positions],
    [test_counts[c] for c in classes],
    width,
    label="Testing"
)

plt.xticks(
    positions,
    classes,
    rotation=90,
    fontsize=8
)

plt.title("Training vs Testing Class Distribution")
plt.xlabel("Disease Class")
plt.ylabel("Number of Images")
plt.legend()

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "train_vs_test_distribution.png",
    dpi=200
)

plt.show()

# --------------------------------------------------
# 7. DISPLAY RANDOM TRAINING IMAGES
# --------------------------------------------------

image_paths = []

for class_name in classes:
    class_dir = DATA_DIR / "train" / class_name

    candidates = [
        p for p in class_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]

    if candidates:
        image_paths.append(
            (class_name, random.choice(candidates))
        )

random.shuffle(image_paths)
image_paths = image_paths[:SAMPLE_COUNT]

columns = 4
rows = (len(image_paths) + columns - 1) // columns

fig, axes = plt.subplots(
    rows,
    columns,
    figsize=(16, 4 * rows)
)

axes = axes.flatten()

for ax, (class_name, image_path) in zip(axes, image_paths):

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        ax.imshow(image)

    ax.set_title(class_name, fontsize=8)
    ax.axis("off")

for ax in axes[len(image_paths):]:
    ax.axis("off")

plt.suptitle("Random PlantVillage Training Images")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "sample_training_images.png",
    dpi=200
)

plt.show()

print("\nEDA reports saved in:", REPORT_DIR)
print("EDA execution completed!")
