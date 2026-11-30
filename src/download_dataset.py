from pathlib import Path
from huggingface_hub import hf_hub_download

# Project directories
DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
METADATA_DIR = DATA_DIR / "metadata"

RAW_DIR.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)

REPO_ID = "mohanty/PlantVillage"
REPO_TYPE = "dataset"

FILES = {
    "data.zip": RAW_DIR / "data.zip",
    "leaf_grouping/leaf-map.json":
        METADATA_DIR / "leaf-map.json",
    "splits/color_train.txt":
        METADATA_DIR / "color_train.txt",
    "splits/color_test.txt":
        METADATA_DIR / "color_test.txt",
}

print("Starting PlantVillage downloads...\n")

for filename, destination in FILES.items():

    print(f"Downloading: {filename}")

    downloaded_file = hf_hub_download(
        repo_id=REPO_ID,
        filename=filename,
        repo_type=REPO_TYPE,
        local_dir="data/download_cache"
    )

    downloaded_file = Path(downloaded_file)

    destination.write_bytes(downloaded_file.read_bytes())

    print(f"Saved to: {destination}\n")

print("All files downloaded successfully!")
