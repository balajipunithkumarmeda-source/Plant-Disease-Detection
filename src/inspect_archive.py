from pathlib import Path
import zipfile
from collections import Counter

ZIP_PATH = Path("data/raw/data.zip")

print("Checking dataset archive...")

if not ZIP_PATH.exists():
    raise FileNotFoundError(f"Archive not found: {ZIP_PATH}")

print(f"Archive size: {ZIP_PATH.stat().st_size / (1024**3):.2f} GB")

with zipfile.ZipFile(ZIP_PATH, "r") as archive:

    print("\nChecking ZIP integrity...")
    bad_file = archive.testzip()

    if bad_file:
        raise ValueError(f"Corrupted file found: {bad_file}")

    print("ZIP integrity: PASSED")

    files = [
        name for name in archive.namelist()
        if not name.endswith("/")
    ]

    print(f"\nTotal files inside archive: {len(files)}")

    print("\nFirst 20 files:")
    for filename in files[:20]:
        print(filename)

    extensions = Counter(
        Path(filename).suffix.lower()
        for filename in files
    )

    print("\nFile extensions:")
    for extension, count in extensions.items():
        print(f"{extension}: {count}")

print("\nArchive inspection completed!")