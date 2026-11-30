"""
Smoke tests for dataset.py and dataloader.py.

Checks dataset sizes, the shared class mapping, batch structure, dtypes,
label ranges, finiteness, augmentation vs determinism, shuffle settings,
split overlaps and dataset integrity, plus loading time / memory figures.

Official test set policy: the test Dataset/DataLoader is constructed and its
length and configuration are inspected, but it is NEVER iterated and no test
image is decoded here.

Run from the project root:
    venv\\Scripts\\python.exe src\\test_dataloader.py

Exits with status 1 if any check fails.
"""

import math
import os
import sys
import time

import torch
from torch.utils.data import RandomSampler, SequentialSampler

from dataloader import create_dataloaders
from dataset import (
    CLASS_MAPPING_PATH,
    DATA_DIR,
    EXTRACTION_MANIFEST,
    NUM_CLASSES,
    TRAIN_MANIFEST,
    VALIDATION_MANIFEST,
)
from validate_preprocessing import directory_summary, sha256

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

BATCH_SIZE = 32
NUM_WORKERS = 0
TRAIN_BATCHES = 3
VAL_BATCHES = 2
RANDOM_SEED = 42

EXPECTED_LENGTHS = {"train": 37056, "validation": 6540, "test": 10709}
IMAGE_SHAPE = (3, 224, 224)

results: list[tuple[str, bool]] = []


def check(name: str, passed: bool) -> None:
    results.append((name, bool(passed)))
    print(f"[{'PASS' if passed else 'FAIL'}] {name}")


def random_ops(dataset) -> list[str]:
    """Names of random transforms in a dataset's transform pipeline."""
    return [type(t).__name__ for t in dataset.transform.transforms
            if type(t).__name__.startswith(("Random", "ColorJitter"))]


def path_set(dataset) -> set[str]:
    return {os.path.normcase(path) for path, _ in dataset.samples}


def check_batch(images, labels, split: str) -> bool:
    """Structure, shape, dtype, label range and finiteness of one batch."""
    return (
        images.ndim == 4
        and tuple(images.shape[1:]) == IMAGE_SHAPE
        and images.shape[0] == labels.shape[0]
        and images.dtype == torch.float32
        and labels.dtype == torch.int64
        and int(labels.min()) >= 0
        and int(labels.max()) < NUM_CLASSES
        and bool(torch.isfinite(images).all())
    )


# --------------------------------------------------
# 2. MAIN
# --------------------------------------------------

def main() -> int:
    torch.manual_seed(RANDOM_SEED)

    print("\n========== ENVIRONMENT ==========")
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("Device for this test: CPU")

    # ---------- Build loaders ----------
    start = time.perf_counter()
    loaders = create_dataloaders(
        batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, seed=RANDOM_SEED
    )
    build_time = time.perf_counter() - start
    train_ds = loaders.train.dataset
    val_ds = loaders.validation.dataset
    test_ds = loaders.test.dataset
    print(f"\nDatasets and loaders built in {build_time:.1f}s "
          f"(includes path-existence check of all {sum(EXPECTED_LENGTHS.values())} files)")
    print(" ", train_ds, "\n ", val_ds, "\n ", test_ds)

    # ---------- Integrity snapshot (before) ----------
    hashed = [TRAIN_MANIFEST, VALIDATION_MANIFEST, EXTRACTION_MANIFEST]
    hashed += [p for p, _ in train_ds.samples[:5]]
    hashed += [p for p, _ in val_ds.samples[:BATCH_SIZE * VAL_BATCHES]]
    before = {
        "hashes": {str(p): sha256(p) for p in hashed},
        "train_dir": directory_summary(DATA_DIR / "train"),
        "test_dir": directory_summary(DATA_DIR / "test"),
    }

    # ---------- 1-3: lengths ----------
    print("\n========== DATASET SIZES ==========")
    for split, ds, loader in [("train", train_ds, loaders.train),
                              ("validation", val_ds, loaders.validation),
                              ("test", test_ds, loaders.test)]:
        expected_batches = math.ceil(len(ds) / BATCH_SIZE)
        print(f"{split:<10} samples={len(ds):>6}  batches/epoch={len(loader):>5} "
              f"(expected {expected_batches})")
        check(f"{split} dataset length = {EXPECTED_LENGTHS[split]}",
              len(ds) == EXPECTED_LENGTHS[split] and len(loader) == expected_batches)

    # ---------- 4: shared class mapping ----------
    print("\n========== CLASS MAPPING ==========")
    same_mapping = (train_ds.class_to_idx is val_ds.class_to_idx is test_ds.class_to_idx)
    labels_used = {split: {lbl for _, lbl in ds.samples}
                   for split, ds in [("train", train_ds), ("validation", val_ds), ("test", test_ds)]}
    print(f"Mapping file: {CLASS_MAPPING_PATH.relative_to(DATA_DIR.parent.parent.parent)}")
    print(f"Classes: {len(loaders.classes)} | idx 0 = {loaders.classes[0]} | "
          f"idx {NUM_CLASSES - 1} = {loaders.classes[-1]}")
    check("All three datasets share one 38-class mapping (saved to JSON)",
          same_mapping and len(loaders.classes) == NUM_CLASSES
          and CLASS_MAPPING_PATH.is_file()
          and all(len(s) == NUM_CLASSES for s in labels_used.values()))

    # ---------- 5-9: training batches ----------
    print("\n========== TRAINING BATCHES ==========")
    train_ok, train_times = True, []
    iterator = iter(loaders.train)
    for i in range(TRAIN_BATCHES):
        start = time.perf_counter()
        images, labels = next(iterator)
        train_times.append(time.perf_counter() - start)
        train_ok &= check_batch(images, labels, "train") and images.shape[0] == BATCH_SIZE
        print(f"batch {i + 1}: images={list(images.shape)} {images.dtype}  "
              f"labels={list(labels.shape)} {labels.dtype}  "
              f"label range=[{int(labels.min())}, {int(labels.max())}]  "
              f"finite={bool(torch.isfinite(images).all())}  "
              f"time={train_times[-1]:.3f}s")
    del iterator
    batch_mb = images.element_size() * images.nelement() / 1024 ** 2
    check(f"Training batches: [{BATCH_SIZE}, 3, 224, 224] float32, int64 labels in "
          f"[0, {NUM_CLASSES - 1}], finite", train_ok)

    # ---------- 10: augmentation active ----------
    print("\n========== AUGMENTATION / DETERMINISM ==========")
    a, _ = train_ds[0]
    b, _ = train_ds[0]
    print(f"Training random ops: {random_ops(train_ds)}")
    check("Training augmentation active (same sample -> different tensors)",
          not torch.equal(a, b) and len(random_ops(train_ds)) == 3)

    # ---------- 11-12: validation deterministic & unshuffled ----------
    def first_val_batches():
        out = []
        for i, batch in enumerate(loaders.validation):
            out.append(batch)
            if i + 1 == VAL_BATCHES:
                break
        return out

    val_times_start = time.perf_counter()
    run1 = first_val_batches()
    val_time = (time.perf_counter() - val_times_start) / VAL_BATCHES
    run2 = first_val_batches()

    val_ok = all(check_batch(img, lbl, "validation") for img, lbl in run1)
    identical = all(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1])
                    for x, y in zip(run1, run2))
    manifest_order = [lbl for _, lbl in val_ds.samples[:BATCH_SIZE * VAL_BATCHES]]
    loader_order = torch.cat([lbl for _, lbl in run1]).tolist()
    print(f"Validation random ops: {random_ops(val_ds) or 'none'}")
    print(f"Two passes identical: {identical} | labels follow manifest order: "
          f"{loader_order == manifest_order}")
    check("Validation batches valid and deterministic across passes",
          val_ok and identical and not random_ops(val_ds))
    check("Validation DataLoader does not shuffle",
          isinstance(loaders.validation.sampler, SequentialSampler)
          and loader_order == manifest_order)

    # ---------- 13: test loader config only (never iterated) ----------
    print("\n========== OFFICIAL TEST LOADER (configuration only) ==========")
    test_dir = os.path.normcase(str(DATA_DIR / "test"))
    all_in_test_dir = all(os.path.normcase(p).startswith(test_dir) for p, _ in test_ds.samples)
    print(f"Sampler: {type(loaders.test.sampler).__name__} | random ops: "
          f"{random_ops(test_ds) or 'none'} | all paths under test/: {all_in_test_dir} | "
          "batches iterated: 0")
    check("Test DataLoader does not shuffle and uses eval transforms",
          isinstance(loaders.test.sampler, SequentialSampler)
          and not random_ops(test_ds) and all_in_test_dir)
    check("Training DataLoader shuffles", isinstance(loaders.train.sampler, RandomSampler))

    # ---------- 14-16: overlaps ----------
    print("\n========== SPLIT OVERLAP ==========")
    train_paths, val_paths, test_paths = path_set(train_ds), path_set(val_ds), path_set(test_ds)
    for name, x, y in [("train/validation", train_paths, val_paths),
                       ("train/test", train_paths, test_paths),
                       ("validation/test", val_paths, test_paths)]:
        overlap = len(x & y)
        check(f"No {name} image-path overlap (found {overlap})", overlap == 0)

    # ---------- Windows multiprocessing (spawn) ----------
    print("\n========== MULTIPROCESSING (num_workers=2) ==========")
    start = time.perf_counter()
    mp_loaders = create_dataloaders(batch_size=BATCH_SIZE, num_workers=2, seed=RANDOM_SEED)
    mp_images, mp_labels = next(iter(mp_loaders.train))
    mp_val_images, _ = next(iter(mp_loaders.validation))
    mp_time = time.perf_counter() - start
    print(f"First train + validation batch with 2 spawned workers: {mp_time:.1f}s "
          "(includes worker start-up)")
    check("num_workers=2 works on Windows (picklable dataset/transforms)",
          check_batch(mp_images, mp_labels, "train")
          and torch.equal(mp_val_images, run1[0][0]))
    del mp_loaders

    # ---------- Integrity (after) ----------
    print("\n========== DATASET INTEGRITY ==========")
    after = {
        "hashes": {str(p): sha256(p) for p in hashed},
        "train_dir": directory_summary(DATA_DIR / "train"),
        "test_dir": directory_summary(DATA_DIR / "test"),
    }
    print("train/ folder: files=%d bytes=%d" % after["train_dir"])
    print("test/  folder: files=%d bytes=%d" % after["test_dir"])
    check(f"Image folders, 3 manifests and {len(hashed) - 3} loaded images unchanged",
          before == after)

    # ---------- Performance summary ----------
    print("\n========== PERFORMANCE (CPU, batch_size=32, num_workers=0) ==========")
    print(f"Training batch load times: {', '.join(f'{t:.3f}s' for t in train_times)} "
          f"(mean {sum(train_times) / len(train_times):.3f}s)")
    print(f"Validation batch load time: {val_time:.3f}s (mean)")
    print(f"Image tensor memory per batch: {batch_mb:.2f} MB")
    mean_train = sum(train_times) / len(train_times)
    print(f"Estimated data-loading time per training epoch ({len(loaders.train)} batches): "
          f"~{mean_train * len(loaders.train) / 60:.1f} min at num_workers=0")

    passed = sum(ok for _, ok in results)
    print("\n========== FINAL STATUS ==========")
    print(f"{passed}/{len(results)} checks passed")
    if passed == len(results):
        print("SUCCESS: Dataset and DataLoader smoke tests passed.")
        return 0
    print("FAILURE: see [FAIL] lines above.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
