
from pathlib import Path
from collections import Counter
import csv
import importlib

try:
    Image = importlib.import_module("PIL.Image")
except ModuleNotFoundError as error:
    raise ModuleNotFoundError(
        "Pillow is required. Install it with: python -m pip install Pillow"
    ) from error

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = (
    PROJECT_ROOT / "data" / "processed" /
    "official_benchmark"
)

MANIFEST = DATA_DIR / "extraction_manifest.csv"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# --------------------------------------------------
# 1. LOAD EXTRACTION MANIFEST
# --------------------------------------------------

with open(MANIFEST, "r", encoding="utf-8") as file:
    records = list(csv.DictReader(file))

expected_counts = {
    "train": Counter(),
    "test": Counter()
}

for record in records:
    expected_counts[record["split"]][record["class"]] += 1

print("Manifest entries:", len(records))

# --------------------------------------------------
# 2. VALIDATE EXTRACTED FOLDERS
# --------------------------------------------------

actual_counts = {
    "train": Counter(),
    "test": Counter()
}

corrupted_images = []
dimension_counts = Counter()
mode_counts = Counter()

for split in ["train", "test"]:

    split_dir = DATA_DIR / split

    if not split_dir.exists():
        raise FileNotFoundError(f"Missing folder: {split_dir}")

    for class_dir in sorted(split_dir.iterdir()):

        if not class_dir.is_dir():
            continue

        for image_path in class_dir.iterdir():

            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            actual_counts[split][class_dir.name] += 1

            try:
                # Verify file integrity
                with Image.open(image_path) as img:
                    img.verify()

                # Reopen to inspect image properties
                with Image.open(image_path) as img:
                    dimension_counts[img.size] += 1
                    mode_counts[img.mode] += 1

            except Exception as error:
                corrupted_images.append(
                    (str(image_path), str(error))
                )

# --------------------------------------------------
# 3. COMPARE EXPECTED AND ACTUAL COUNTS
# --------------------------------------------------

print("\n========== IMAGE COUNT VALIDATION ==========")

for split in ["train", "test"]:

    expected = expected_counts[split]
    actual = actual_counts[split]

    print(f"\n{split.upper()}")
    print("Expected images:", sum(expected.values()))
    print("Actual images:", sum(actual.values()))
    print("Expected classes:", len(expected))
    print("Actual classes:", len(actual))

    if expected != actual:
        print("COUNT MISMATCH DETECTED")

        for class_name in sorted(set(expected) | set(actual)):
            if expected[class_name] != actual[class_name]:
                print(
                    class_name,
                    "Expected:", expected[class_name],
                    "Actual:", actual[class_name]
                )
    else:
        print("Class-wise counts: MATCH")

# --------------------------------------------------
# 4. IMAGE QUALITY SUMMARY
# --------------------------------------------------

print("\n========== IMAGE QUALITY ==========")

print("Total readable images:", sum(dimension_counts.values()))
print("Corrupted images:", len(corrupted_images))

print("\nImage dimensions:")
for dimensions, count in dimension_counts.most_common():
    print(dimensions, ":", count)

print("\nImage color modes:")
for mode, count in mode_counts.items():
    print(mode, ":", count)

if corrupted_images:
    print("\nCorrupted image examples:")
    for path, error in corrupted_images[:10]:
        print(path, error)

# --------------------------------------------------
# 5. FINAL VALIDATION STATUS
# --------------------------------------------------

expected_total = 43596 + 10709
actual_total = sum(
    sum(counts.values())
    for counts in actual_counts.values()
)

valid = (
    len(records) == expected_total
    and actual_total == expected_total
    and expected_counts == actual_counts
    and len(corrupted_images) == 0
    and len(actual_counts["train"]) == 38
    and len(actual_counts["test"]) == 38
)

print("\n========== FINAL STATUS ==========")

if valid:
    print("SUCCESS: Dataset integrity validation passed.")
else:
    print("WARNING: Dataset integrity validation needs attention.")
