"""
DataLoader factory for the PlantVillage official benchmark.

    from dataloader import create_dataloaders

    loaders = create_dataloaders(batch_size=32, num_workers=0)
    for images, labels in loaders.train: ...        # augmented, shuffled
    for images, labels in loaders.validation: ...   # deterministic, ordered
    # loaders.test is reserved for the FINAL benchmark evaluation only.

Splits:
    train       train_manifest.csv                     get_train_transforms()
    validation  validation_manifest.csv                get_eval_transforms()
    test        extraction_manifest.csv, split=="test" get_eval_transforms()

Windows notes: worker processes are spawned, so scripts that use
num_workers > 0 must guard their entry point with
`if __name__ == "__main__":`. All dataset/transform objects are picklable.
"""

from typing import NamedTuple, Optional

import torch
from torch.utils.data import DataLoader

from dataset import (
    EXTRACTION_MANIFEST,
    TRAIN_MANIFEST,
    VALIDATION_MANIFEST,
    PlantDiseaseDataset,
    load_class_mapping,
)
from transforms import get_eval_transforms, get_train_transforms

DEFAULT_BATCH_SIZE = 32
DEFAULT_NUM_WORKERS = 0


class PlantDataLoaders(NamedTuple):
    """The three loaders plus the shared label information."""
    train: DataLoader
    validation: DataLoader
    test: DataLoader
    class_to_idx: dict[str, int]
    classes: list[str]          # index -> class name


def create_datasets(class_to_idx: Optional[dict[str, int]] = None):
    """Build the train, validation and official test datasets with one
    shared class mapping. Returns (train_ds, val_ds, test_ds, class_to_idx)."""
    if class_to_idx is None:
        class_to_idx = load_class_mapping()

    train_ds = PlantDiseaseDataset(
        TRAIN_MANIFEST, "train", class_to_idx, get_train_transforms()
    )
    val_ds = PlantDiseaseDataset(
        VALIDATION_MANIFEST, "validation", class_to_idx, get_eval_transforms()
    )
    test_ds = PlantDiseaseDataset(
        EXTRACTION_MANIFEST, "test", class_to_idx, get_eval_transforms(),
        filter_by_split=True,
    )
    return train_ds, val_ds, test_ds, class_to_idx


def create_dataloaders(
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    seed: Optional[int] = None,
) -> PlantDataLoaders:
    """Create train / validation / test DataLoaders.

    Args:
        batch_size: samples per batch (all splits).
        num_workers: loader worker processes; 0 = load in the main process.
        seed: optional seed for the training shuffle order (reproducibility).
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}")

    train_ds, val_ds, test_ds, class_to_idx = create_datasets()

    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),   # only useful with a GPU
        "persistent_workers": num_workers > 0,
        "drop_last": False,
    }

    train_loader = DataLoader(train_ds, shuffle=True, generator=generator, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, **common)

    return PlantDataLoaders(
        train=train_loader,
        validation=val_loader,
        test=test_loader,
        class_to_idx=class_to_idx,
        classes=train_ds.classes,
    )
