"""
Manifest-based PyTorch Dataset for the PlantVillage official benchmark.

Key ideas
---------
* The manifest's `output_path` column is the single authoritative image
  location. Paths are never rebuilt from the `split` column, because the
  validation images physically live under train/ while their manifest
  records say split == "validation".
* One class-to-index mapping is built from the training manifest (sorted
  class names, exactly 38 classes), saved to class_to_idx.json and shared by
  the training, validation and official test datasets. Once that file
  exists, it is loaded and verified rather than regenerated, so label
  indices stay stable for future training runs and inference.
* Images are loaded lazily in __getitem__; only (path, label) pairs are
  held in memory.

Typical use (see dataloader.py for the full loaders):

    from dataset import PlantDiseaseDataset, TRAIN_MANIFEST, load_class_mapping
    from transforms import get_train_transforms

    class_to_idx = load_class_mapping()
    train_ds = PlantDiseaseDataset(TRAIN_MANIFEST, "train", class_to_idx,
                                   get_train_transforms())
"""

from pathlib import Path, PureWindowsPath
import csv
import json
import os
from collections import Counter
from typing import Callable, Optional

import torch
from torch.utils.data import Dataset

from transforms import load_rgb_image

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = (
    PROJECT_ROOT / "data" / "processed" /
    "official_benchmark"
)

TRAIN_MANIFEST = DATA_DIR / "train_manifest.csv"
VALIDATION_MANIFEST = DATA_DIR / "validation_manifest.csv"
EXTRACTION_MANIFEST = DATA_DIR / "extraction_manifest.csv"   # source of test records
CLASS_MAPPING_PATH = DATA_DIR / "class_to_idx.json"

NUM_CLASSES = 38
REQUIRED_COLUMNS = ("split", "class", "zip_path", "output_path")
VALID_SPLITS = ("train", "validation", "test")


# --------------------------------------------------
# 2. PATH AND MANIFEST HELPERS
# --------------------------------------------------

def resolve_image_path(manifest_path_value: str) -> Path:
    """Convert a manifest `output_path` (project-relative, Windows-style
    backslashes) into an absolute path that works regardless of the current
    working directory or operating system."""
    if not manifest_path_value or not manifest_path_value.strip():
        raise ValueError("Empty output_path value in manifest")
    relative = Path(*PureWindowsPath(manifest_path_value.strip()).parts)
    return relative if relative.is_absolute() else PROJECT_ROOT / relative


def load_manifest(manifest_path: Path) -> list[dict]:
    """Read a manifest CSV and verify that it exists, has the required
    columns and is not empty. The file is opened read-only."""
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        missing = set(REQUIRED_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"{manifest_path.name} is missing required columns: {sorted(missing)}"
            )
        records = list(reader)

    if not records:
        raise ValueError(f"Manifest is empty: {manifest_path}")

    return records


# --------------------------------------------------
# 3. CLASS MAPPING (shared by every split)
# --------------------------------------------------

def build_class_mapping(train_manifest: Path = TRAIN_MANIFEST) -> dict[str, int]:
    """Build the deterministic mapping from sorted training class names."""
    classes = sorted({row["class"] for row in load_manifest(train_manifest)})
    if len(classes) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} classes in {train_manifest.name}, found {len(classes)}"
        )
    return {name: index for index, name in enumerate(classes)}


def load_class_mapping(
    mapping_path: Path = CLASS_MAPPING_PATH,
    train_manifest: Path = TRAIN_MANIFEST,
) -> dict[str, int]:
    """Return the project-wide class mapping.

    * If the JSON file does not exist, it is created from the training
      manifest.
    * If it exists, it is loaded and checked against the training manifest.
      A mismatch raises an error instead of silently rewriting the file,
      because changing indices would invalidate trained models.
    """
    expected = build_class_mapping(train_manifest)

    if not mapping_path.exists():
        payload = {
            "num_classes": len(expected),
            "source": train_manifest.name,
            "classes": list(expected),          # index -> class name
            "class_to_idx": expected,           # class name -> index
        }
        mapping_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return expected

    try:
        stored = json.loads(mapping_path.read_text(encoding="utf-8"))["class_to_idx"]
    except (json.JSONDecodeError, KeyError) as error:
        raise ValueError(f"Invalid class mapping file {mapping_path}: {error}") from error

    if stored != expected:
        raise ValueError(
            f"{mapping_path.name} does not match the classes in {train_manifest.name}. "
            "Refusing to overwrite it; inspect the file manually."
        )
    return stored


# --------------------------------------------------
# 4. DATASET
# --------------------------------------------------

class PlantDiseaseDataset(Dataset):
    """PlantVillage images listed in a manifest, returned as (tensor, label).

    Args:
        manifest_path: CSV with columns split, class, zip_path, output_path.
        split: "train", "validation" or "test".
        class_to_idx: shared mapping from load_class_mapping().
        transform: callable applied to the RGB PIL image
            (get_train_transforms() or get_eval_transforms()).
        filter_by_split: if True, keep only rows whose split matches `split`
            (used for extraction_manifest.csv, which holds train + test).
            If False, every row must already belong to `split`.
        check_files: verify every image path exists at construction time.
    """

    def __init__(
        self,
        manifest_path: Path,
        split: str,
        class_to_idx: dict[str, int],
        transform: Optional[Callable] = None,
        filter_by_split: bool = False,
        check_files: bool = True,
    ):
        if split not in VALID_SPLITS:
            raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")
        if len(class_to_idx) != NUM_CLASSES:
            raise ValueError(f"class_to_idx must have {NUM_CLASSES} classes")

        self.manifest_path = Path(manifest_path)
        self.split = split
        self.class_to_idx = class_to_idx
        self.classes = sorted(class_to_idx, key=class_to_idx.get)
        self.transform = transform

        records = load_manifest(self.manifest_path)
        if filter_by_split:
            records = [row for row in records if row["split"] == split]
            if not records:
                raise ValueError(f"No '{split}' records in {self.manifest_path.name}")

        # Only plain strings/ints are stored: small and picklable for workers.
        self.samples: list[tuple[str, int]] = self._validate(records, check_files)

    def _validate(self, records: list[dict], check_files: bool) -> list[tuple[str, int]]:
        """Validate every record and return (absolute path, label) pairs."""
        name = self.manifest_path.name

        wrong_split = Counter(row["split"] for row in records if row["split"] != self.split)
        if wrong_split:
            raise ValueError(
                f"{name}: expected only '{self.split}' records, also found {dict(wrong_split)}"
            )

        unknown = sorted({row["class"] for row in records} - set(self.class_to_idx))
        if unknown:
            raise ValueError(f"{name}: classes not in the training mapping: {unknown}")

        samples, seen, missing = [], set(), []
        for row in records:
            path = resolve_image_path(row["output_path"])
            key = os.path.normcase(str(path))   # case-insensitive on Windows
            if key in seen:
                raise ValueError(f"{name}: duplicate image path {path}")
            seen.add(key)

            if check_files and not path.is_file():
                missing.append(path)

            label = self.class_to_idx[row["class"]]
            if not (isinstance(label, int) and 0 <= label < NUM_CLASSES):
                raise ValueError(f"{name}: invalid label {label!r} for {path}")
            samples.append((str(path), label))

        if missing:
            examples = "\n  ".join(str(p) for p in missing[:5])
            raise FileNotFoundError(
                f"{name}: {len(missing)} image file(s) missing, e.g.:\n  {examples}"
            )

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        try:
            image = load_rgb_image(Path(path))
        except (FileNotFoundError, ValueError) as error:
            raise RuntimeError(
                f"Failed to load {self.split} sample #{index}: {path}\n{error}"
            ) from error

        if self.transform is not None:
            image = self.transform(image)
        return image, label

    def class_counts(self) -> dict[str, int]:
        """Number of samples per class name (useful for imbalance analysis)."""
        counts = Counter(label for _, label in self.samples)
        return {name: counts[idx] for name, idx in self.class_to_idx.items()}

    def __repr__(self) -> str:
        return (f"{self.__class__.__name__}(split={self.split!r}, "
                f"samples={len(self)}, classes={len(self.class_to_idx)}, "
                f"manifest={self.manifest_path.name})")
