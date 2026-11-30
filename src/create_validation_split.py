
from pathlib import Path
import csv

from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = (
    PROJECT_ROOT / "data" / "processed" /
    "official_benchmark"
)

MANIFEST_PATH = DATA_DIR / "extraction_manifest.csv"

TRAIN_OUTPUT = DATA_DIR / "train_manifest.csv"
VAL_OUTPUT = DATA_DIR / "validation_manifest.csv"

VALIDATION_SIZE = 0.15
RANDOM_SEED = 42

# 1. Load original extraction manifest
with open(MANIFEST_PATH, "r", encoding="utf-8") as file:
    records = list(csv.DictReader(file))

# 2. Select only original training images
original_train = [
    row for row in records
    if row["split"] == "train"
]

labels = [row["class"] for row in original_train]

# 3. Stratified split
train_records, val_records = train_test_split(
    original_train,
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_SEED,
    stratify=labels
)

# 4. Save manifests
fieldnames = [
    "split",
    "class",
    "zip_path",
    "output_path"
]

def save_manifest(path, records, split_name):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for row in records:
            updated_row = row.copy()
            updated_row["split"] = split_name
            writer.writerow(updated_row)

save_manifest(TRAIN_OUTPUT, train_records, "train")
save_manifest(VAL_OUTPUT, val_records, "validation")

# 5. Verify class distribution
def get_counts(records):
    counts = {}

    for row in records:
        class_name = row["class"]
        counts[class_name] = counts.get(class_name, 0) + 1

    return counts

train_counts = get_counts(train_records)
val_counts = get_counts(val_records)

print("========== VALIDATION SPLIT SUMMARY ==========")

print("New training images:", len(train_records))
print("Validation images:", len(val_records))
print("Training classes:", len(train_counts))
print("Validation classes:", len(val_counts))

print("\nClass-wise distribution:")

for class_name in sorted(train_counts):
    print(
        f"{class_name}: "
        f"Train = {train_counts[class_name]}, "
        f"Validation = {val_counts[class_name]}"
    )

print("\nTraining manifest:", TRAIN_OUTPUT)
print("Validation manifest:", VAL_OUTPUT)

print("\nValidation split completed!")
