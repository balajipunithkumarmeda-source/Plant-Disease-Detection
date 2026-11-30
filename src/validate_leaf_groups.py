import json
import re
from pathlib import Path
from collections import Counter, defaultdict

METADATA_DIR = Path("data/metadata")

# Load leaf map
with open(METADATA_DIR / "leaf-map.json", "r", encoding="utf-8") as f:
    leaf_map = json.load(f)

# Normalize dictionary keys
leaf_map = {
    key.lower().strip(): value
    for key, value in leaf_map.items()
}

def read_manifest(filename):
    with open(METADATA_DIR / filename, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def get_leaf_id(image_path):
    parts = image_path.split("/")

    class_name = parts[2]
    file_name = parts[3]

    # Reproduce the repository's filename matching logic
    image_identifier = file_name.replace("_final_masked", "")

    if "___" in image_identifier:
        image_identifier = image_identifier.split("___")[-1]

    image_identifier = image_identifier.split("copy")[0]

    image_identifier = re.sub(
        r"\.(jpg|jpeg|png)$",
        "",
        image_identifier,
        flags=re.IGNORECASE
    )

    image_identifier = image_identifier.strip()

    lookup_key = image_identifier.lower().strip()

    if lookup_key in leaf_map:
        suggestions = leaf_map[lookup_key]

        if len(suggestions) == 1:
            return suggestions[0], "mapped"

        for suggestion in suggestions:
            if class_name in suggestion:
                return suggestion, "mapped"

        return f"fallback_{image_identifier}", "fallback"

    return f"fallback_{image_identifier}", "fallback"


# Read official splits
train_files = read_manifest("color_train.txt")
test_files = read_manifest("color_test.txt")

# Map images to physical leaf IDs
train_groups = {}
test_groups = {}

train_status = Counter()
test_status = Counter()

for path in train_files:
    leaf_id, status = get_leaf_id(path)
    train_groups[path] = leaf_id
    train_status[status] += 1

for path in test_files:
    leaf_id, status = get_leaf_id(path)
    test_groups[path] = leaf_id
    test_status[status] += 1

# Separate verified map matches from fallback IDs
train_mapped = {
    train_groups[path]
    for path in train_files
    if get_leaf_id(path)[1] == "mapped"
}

test_mapped = {
    test_groups[path]
    for path in test_files
    if get_leaf_id(path)[1] == "mapped"
}

train_fallback = {
    train_groups[path]
    for path in train_files
    if get_leaf_id(path)[1] == "fallback"
}

test_fallback = {
    test_groups[path]
    for path in test_files
    if get_leaf_id(path)[1] == "fallback"
}

mapped_overlap = train_mapped.intersection(test_mapped)
fallback_overlap = train_fallback.intersection(test_fallback)

print("=" * 60)
print("PHYSICAL LEAF GROUP VALIDATION")
print("=" * 60)

print("\nLEAF MAP:")
print("Total leaf-map entries:", len(leaf_map))

print("\nTRAINING:")
print("Total images:", len(train_files))
print("Mapped images:", train_status["mapped"])
print("Fallback images:", train_status["fallback"])
print("Unique mapped leaf groups:", len(train_mapped))

print("\nTESTING:")
print("Total images:", len(test_files))
print("Mapped images:", test_status["mapped"])
print("Fallback images:", test_status["fallback"])
print("Unique mapped leaf groups:", len(test_mapped))

print("\nOVERLAP CHECK:")
print("Mapped physical leaf overlap:", len(mapped_overlap))
print("Fallback identifier overlap:", len(fallback_overlap))

if mapped_overlap:
    print("\nFirst overlapping mapped groups:")
    for leaf_id in list(mapped_overlap)[:10]:
        print(leaf_id)

print("\n" + "=" * 60)

if not mapped_overlap:
    print("No overlap among successfully mapped leaf groups.")
else:
    print("WARNING: Mapped physical-leaf overlap detected!")

if train_status["fallback"] or test_status["fallback"]:
    print("WARNING: Some images could not be confidently mapped.")

print("\nValidation completed.")
