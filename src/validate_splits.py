from pathlib import Path
import zipfile
from collections import Counter

ZIP_PATH = Path("data/raw/data.zip")
METADATA_DIR = Path("data/metadata")

def read_manifest(filename):
    path = METADATA_DIR / filename

    with open(path, "r", encoding="utf-8") as file:
        return {
            line.strip()
            for line in file
            if line.strip()
        }

train_files = read_manifest("color_train.txt")
test_files = read_manifest("color_test.txt")

print("TRAIN IMAGES:", len(train_files))
print("TEST IMAGES:", len(test_files))

# Check overlap
overlap = train_files.intersection(test_files)

print("\nTrain/Test path overlap:", len(overlap))

# Extract class names from paths
train_classes = Counter(
    path.split("/")[2] for path in train_files
)

test_classes = Counter(
    path.split("/")[2] for path in test_files
)

print("\nTraining classes:", len(train_classes))
print("Testing classes:", len(test_classes))

print("\nTraining class distribution:")
for class_name, count in sorted(train_classes.items()):
    print(f"{class_name}: {count}")

print("\nTesting class distribution:")
for class_name, count in sorted(test_classes.items()):
    print(f"{class_name}: {count}")

# Verify every manifest image exists in ZIP
with zipfile.ZipFile(ZIP_PATH, "r") as archive:
    archive_files = set(archive.namelist())

    missing_train = train_files - archive_files
    missing_test = test_files - archive_files

print("\nMissing training images:", len(missing_train))
print("Missing testing images:", len(missing_test))

if overlap:
    raise ValueError("Train/test image overlap detected!")

if missing_train or missing_test:
    raise ValueError("Some manifest images are missing from the ZIP!")

print("\nBasic split validation PASSED!")
