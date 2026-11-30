from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import csv
import shutil

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ZIP_PATH = PROJECT_ROOT / "data" / "raw" / "data.zip"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

TRAIN_FILE = METADATA_DIR / "color_train.txt"
TEST_FILE = METADATA_DIR / "color_test.txt"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "official_benchmark"

# --------------------------------------------------
# 2. READ METADATA
# --------------------------------------------------

def read_metadata(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        paths = [
            line.strip()
            for line in file
            if line.strip()
        ]

    if len(paths) != len(set(paths)):
        raise ValueError(
            f"Duplicate image paths found in {file_path.name}"
        )

    return paths


train_paths = read_metadata(TRAIN_FILE)
test_paths = read_metadata(TEST_FILE)

print("Training metadata:", len(train_paths))
print("Testing metadata:", len(test_paths))

# --------------------------------------------------
# 3. VALIDATE TRAIN/TEST SEPARATION
# --------------------------------------------------

overlap = set(train_paths).intersection(set(test_paths))

if overlap:
    raise ValueError(
        f"Train/test overlap detected: {len(overlap)} paths"
    )

print("Train/test path overlap: 0")

# --------------------------------------------------
# 4. CHECK OUTPUT DIRECTORY
# --------------------------------------------------

if OUTPUT_DIR.exists():
    existing_images = [
        path for path in OUTPUT_DIR.rglob("*")
        if path.is_file()
    ]

    if existing_images:
        raise FileExistsError(
            f"Output folder already contains files: {OUTPUT_DIR}\n"
            "Please inspect or back up the existing folder before "
            "running the extraction again."
        )

# --------------------------------------------------
# 5. EXTRACT ONLY OFFICIAL BENCHMARK IMAGES
# --------------------------------------------------

manifest = []
class_counts = {
    "train": {},
    "test": {}
}

def extract_split(archive, metadata_paths, split):
    extracted_count = 0

    for index, zip_path in enumerate(metadata_paths, start=1):

        relative_path = PurePosixPath(zip_path)

        # Validate expected archive structure
        if (
            relative_path.is_absolute()
            or len(relative_path.parts) != 4
            or relative_path.parts[0] != "raw"
            or relative_path.parts[1] != "color"
        ):
            raise ValueError(f"Unexpected metadata path: {zip_path}")

        class_name = relative_path.parts[2]
        filename = relative_path.parts[3]

        output_path = OUTPUT_DIR / split / class_name / filename

        # Ensure output remains inside the intended directory
        output_path.resolve().relative_to(OUTPUT_DIR.resolve())

        if output_path.exists():
            raise FileExistsError(
                f"Destination already exists: {output_path}"
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Extract this exact ZIP member
        with archive.open(zip_path, "r") as source:
            with open(output_path, "wb") as destination:
                shutil.copyfileobj(source, destination)

        extracted_count += 1

        class_counts[split][class_name] = (
            class_counts[split].get(class_name, 0) + 1
        )

        manifest.append({
            "split": split,
            "class": class_name,
            "zip_path": zip_path,
            "output_path": str(
                output_path.relative_to(PROJECT_ROOT)
            )
        })

        if index % 1000 == 0:
            print(f"{split}: extracted {index} images")

    return extracted_count


with ZipFile(ZIP_PATH, "r") as archive:

    zip_names = set(archive.namelist())

    # Check that every metadata path exists in the ZIP
    all_metadata_paths = train_paths + test_paths

    missing_paths = [
        path for path in all_metadata_paths
        if path not in zip_names
    ]

    if missing_paths:
        raise FileNotFoundError(
            f"{len(missing_paths)} metadata paths are missing "
            f"from the ZIP. Example: {missing_paths[:5]}"
        )

    print("All metadata paths found in ZIP.")

    train_count = extract_split(
        archive, train_paths, "train"
    )

    test_count = extract_split(
        archive, test_paths, "test"
    )

# --------------------------------------------------
# 6. SAVE EXTRACTION MANIFEST
# --------------------------------------------------

manifest_path = OUTPUT_DIR / "extraction_manifest.csv"

with open(manifest_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "split",
            "class",
            "zip_path",
            "output_path"
        ]
    )

    writer.writeheader()
    writer.writerows(manifest)

# --------------------------------------------------
# 7. FINAL SUMMARY
# --------------------------------------------------

print("\n========== EXTRACTION SUMMARY ==========")

print("Training images extracted:", train_count)
print("Testing images extracted:", test_count)
print("Total images extracted:", train_count + test_count)

print("Training classes:", len(class_counts["train"]))
print("Testing classes:", len(class_counts["test"]))

print("\nTraining images per class:")
for class_name, count in sorted(class_counts["train"].items()):
    print(f"{class_name}: {count}")

print("\nTesting images per class:")
for class_name, count in sorted(class_counts["test"].items()):
    print(f"{class_name}: {count}")

print("\nManifest saved at:", manifest_path)
print("Extraction completed successfully!")