from pathlib import Path
from zipfile import ZipFile

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ZIP_PATH = PROJECT_ROOT / "data" / "raw" / "data.zip"
TRAIN_FILE = PROJECT_ROOT / "data" / "metadata" / "color_train.txt"
TEST_FILE = PROJECT_ROOT / "data" / "metadata" / "color_test.txt"

# 1. Check whether all required files exist
for path in [ZIP_PATH, TRAIN_FILE, TEST_FILE]:
    print(f"{path.name}: {'FOUND' if path.exists() else 'NOT FOUND'}")

if not all(path.exists() for path in [ZIP_PATH, TRAIN_FILE, TEST_FILE]):
    raise FileNotFoundError("One or more required dataset files are missing.")

# 2. Inspect training metadata
print("\n--- TRAIN METADATA (first 10 lines) ---")
train_lines = TRAIN_FILE.read_text(encoding="utf-8").splitlines()
for line in train_lines[:10]:
    print(repr(line))

# 3. Inspect testing metadata
print("\n--- TEST METADATA (first 10 lines) ---")
test_lines = TEST_FILE.read_text(encoding="utf-8").splitlines()
for line in test_lines[:10]:
    print(repr(line))

print("\nTraining metadata entries:", len(train_lines))
print("Testing metadata entries:", len(test_lines))

# 4. Inspect ZIP structure
print("\n--- ZIP CONTENTS (first 20 files) ---")

with ZipFile(ZIP_PATH, "r") as archive:
    image_files = [
        name for name in archive.namelist()
        if name.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    for name in image_files[:20]:
        print(name)

    print("\nTotal images inside ZIP:", len(image_files))
