
import json
import re
import csv
from pathlib import Path
from collections import defaultdict

META = Path("data/metadata")

with open(META / "leaf-map.json", encoding="utf-8") as f:
    leaf_map = json.load(f)

leaf_map = {k.lower().strip(): v for k, v in leaf_map.items()}

def read_manifest(filename):
    with open(META / filename, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

def identify_leaf(path):
    parts = path.split("/")
    class_name = parts[2]
    filename = parts[3]

    identifier = filename.replace("_final_masked", "")

    if "___" in identifier:
        identifier = identifier.split("___")[-1]

    identifier = identifier.split("copy")[0]
    identifier = re.sub(
        r"\.(jpg|jpeg|png)$", "", identifier,
        flags=re.IGNORECASE
    ).strip()

    key = identifier.lower()

    if key in leaf_map:
        suggestions = leaf_map[key]

        if len(suggestions) == 1:
            return suggestions[0], "mapped"

        for suggestion in suggestions:
            if class_name in suggestion:
                return suggestion, "mapped"

    return f"fallback_{identifier}", "fallback"


train = read_manifest("color_train.txt")
test = read_manifest("color_test.txt")

train_fallback = defaultdict(list)
test_fallback = defaultdict(list)

for path in train:
    leaf_id, status = identify_leaf(path)
    if status == "fallback":
        train_fallback[leaf_id].append(path)

for path in test:
    leaf_id, status = identify_leaf(path)
    if status == "fallback":
        test_fallback[leaf_id].append(path)

overlap_ids = set(train_fallback) & set(test_fallback)

print("Overlapping fallback identifiers:", len(overlap_ids))

rows = []

for leaf_id in sorted(overlap_ids):
    train_paths = train_fallback[leaf_id]
    test_paths = test_fallback[leaf_id]

    print("\n" + "=" * 70)
    print("Fallback ID:", leaf_id)

    print("Training images:")
    for path in train_paths:
        print(" ", path)

    print("Testing images:")
    for path in test_paths:
        print(" ", path)

    for train_path in train_paths:
        for test_path in test_paths:
            rows.append([
                leaf_id,
                train_path,
                test_path,
                train_path.split("/")[2],
                test_path.split("/")[2]
            ])

output = Path("data/metadata/fallback_overlap.csv")

with open(output, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "fallback_id",
        "train_image",
        "test_image",
        "train_class",
        "test_class"
    ])
    writer.writerows(rows)

print("\nTotal overlapping image pairs:", len(rows))
print("Report saved to:", output)
