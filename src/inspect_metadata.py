import json
from pathlib import Path

leaf_map_path = Path("data/metadata/leaf-map.json")

with open(leaf_map_path, "r", encoding="utf-8") as file:
    leaf_map = json.load(file)

print("=" * 60)
print("LEAF MAP STRUCTURE")
print("=" * 60)

print("Data type:", type(leaf_map).__name__)
print("Total entries:", len(leaf_map))

# Inspect first 10 dictionary entries
for index, (key, value) in enumerate(leaf_map.items()):

    if index >= 10:
        break

    print(f"\nEntry {index + 1}")
    print("Key:", repr(key))
    print("Value type:", type(value).__name__)
    print("Value:", repr(value)[:1500])

# Inspect one value's structure
if leaf_map:
    first_value = next(iter(leaf_map.values()))

    print("\n" + "=" * 60)
    print("VALUE STRUCTURE")
    print("=" * 60)

    if isinstance(first_value, dict):
        print("Value keys:", list(first_value.keys()))

    elif isinstance(first_value, list):
        print("List length:", len(first_value))
        print("First 5 elements:", first_value[:5])

    else:
        print("Value:", repr(first_value))

print("\nInspection completed!")

