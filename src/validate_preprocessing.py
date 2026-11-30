"""
Validation checks for the preprocessing pipeline in transforms.py.

Checks performed:
  1. Environment: PyTorch / Torchvision versions, CUDA availability (info only).
  2. Per-sample: original size and mode, tensor shape, dtype, finiteness.
  3. RGB conversion: synthetic RGBA / L / P images, plus any real non-RGB
     image found in the training or validation manifests.
  4. Training transforms produce different views of the same image.
  5. Evaluation transforms are deterministic and contain no random ops.
  6. Denormalization yields values in [0, 1].
  7. The dataset and manifests are unchanged (hashes, file counts, sizes).

Only the training and validation manifests are read; the official test
images are counted for the integrity check but never opened.

Run from the project root:
    venv\\Scripts\\python.exe src\\validate_preprocessing.py

Exits with status 1 if any check fails.
"""

from pathlib import Path
import hashlib
import os
import sys
import time

import torch
import torchvision
from PIL import Image
from torchvision import transforms as T

from preview_preprocessing import (
    DATA_DIR,
    RANDOM_SEED,
    TRAIN_MANIFEST,
    load_manifest,
    resolve_image_path,
    select_samples,
)
from transforms import (
    IMAGE_SIZE,
    ConvertToRGB,
    denormalize,
    get_eval_transforms,
    get_train_transforms,
    load_rgb_image,
)

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

VALIDATION_MANIFEST = DATA_DIR / "validation_manifest.csv"
EXTRACTION_MANIFEST = DATA_DIR / "extraction_manifest.csv"

SAMPLE_COUNT = 8
REPEATS = 10

EXPECTED_SHAPE = (3, IMAGE_SIZE, IMAGE_SIZE)
EXPECTED_DTYPE = torch.float32

results: list[tuple[str, bool]] = []


def check(name: str, passed: bool) -> None:
    """Record and print a single PASS/FAIL result."""
    results.append((name, bool(passed)))
    print(f"[{'PASS' if passed else 'FAIL'}] {name}")


def validate_tensor(tensor: torch.Tensor) -> bool:
    return (
        tuple(tensor.shape) == EXPECTED_SHAPE
        and tensor.dtype == EXPECTED_DTYPE
        and bool(torch.isfinite(tensor).all())
    )


# --------------------------------------------------
# 2. DATASET INTEGRITY SNAPSHOT
# --------------------------------------------------

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def directory_summary(directory: Path) -> tuple[int, int]:
    """(file count, total bytes) for all files under `directory`."""
    count = total = 0
    for root, _, files in os.walk(directory):
        for name in files:
            count += 1
            total += os.path.getsize(os.path.join(root, name))
    return count, total


def snapshot(hashed_files: list[Path]) -> dict:
    """Capture hashes of key files plus counts/sizes of split folders."""
    return {
        "hashes": {str(p): sha256(p) for p in hashed_files},
        "train_dir": directory_summary(DATA_DIR / "train"),
        "test_dir": directory_summary(DATA_DIR / "test"),
    }


# --------------------------------------------------
# 3. CHECKS
# --------------------------------------------------

def report_environment() -> None:
    print("\n========== ENVIRONMENT ==========")
    print("Python:", sys.version.split()[0])
    print("PyTorch:", torch.__version__)
    print("Torchvision:", torchvision.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("CUDA build:", torch.version.cuda)
        print("GPU:", torch.cuda.get_device_name(0))
    print("Preprocessing device: CPU (GPU not required for this stage)")


def check_samples(samples, train_tf, eval_tf) -> None:
    print("\n========== PER-SAMPLE TENSOR CHECKS ==========")
    resize_only = T.Compose(eval_tf.transforms[:2])  # RGB + resize, still PIL

    all_ok = True
    for record in samples:
        path = resolve_image_path(record["output_path"])
        with Image.open(path) as raw:
            original_size, original_mode = raw.size, raw.mode

        image = load_rgb_image(path)
        resized = resize_only(image)
        eval_tensor = eval_tf(image)
        train_tensor = train_tf(image)

        ok = validate_tensor(eval_tensor) and validate_tensor(train_tensor)
        all_ok &= ok
        print(
            f"{record['class'][:40]:<40} "
            f"orig={original_size[0]}x{original_size[1]} {original_mode:<4} "
            f"loaded={image.mode} resized={resized.size[0]}x{resized.size[1]} "
            f"tensor={list(eval_tensor.shape)} {eval_tensor.dtype} "
            f"finite={bool(torch.isfinite(eval_tensor).all() and torch.isfinite(train_tensor).all())} "
            f"range=[{eval_tensor.min():.3f}, {eval_tensor.max():.3f}]"
        )

    check(f"All {len(samples)} samples -> shape {list(EXPECTED_SHAPE)}, "
          f"{EXPECTED_DTYPE}, finite (train and eval)", all_ok)


def check_rgb_conversion(eval_tf, train_tf, manifest_records) -> None:
    print("\n========== RGB CONVERSION ==========")

    # Synthetic images in modes that must be converted
    for mode in ("RGBA", "L", "P"):
        synthetic = Image.new(mode, (256, 256))
        converted = ConvertToRGB()(synthetic)
        tensor = eval_tf(synthetic)
        check(
            f"Synthetic {mode} -> {converted.mode}, tensor {list(tensor.shape)}",
            converted.mode == "RGB" and validate_tensor(tensor)
            and validate_tensor(train_tf(synthetic)),
        )

    # Real non-RGB images in train + validation manifests (headers only)
    start = time.perf_counter()
    non_rgb = []
    for record in manifest_records:
        path = resolve_image_path(record["output_path"])
        with Image.open(path) as image:  # lazy: reads header, not pixels
            if image.mode != "RGB":
                non_rgb.append((record, image.mode))
    elapsed = time.perf_counter() - start
    print(f"Scanned {len(manifest_records)} train+validation image headers "
          f"in {elapsed:.1f}s; non-RGB found: {len(non_rgb)}")

    if not non_rgb:
        print("No non-RGB image in train/validation (it may be in the test "
              "set, which is intentionally not opened). Synthetic checks cover it.")
        return

    for record, mode in non_rgb:
        path = resolve_image_path(record["output_path"])
        image = load_rgb_image(path)
        tensor = eval_tf(image)
        print(f"  {record['split']} | {record['class']} | {path.name} | mode={mode}")
        check(
            f"Real {mode} image -> {image.mode}, tensor {list(tensor.shape)}",
            image.mode == "RGB" and validate_tensor(tensor),
        )


def check_determinism(sample, train_tf, eval_tf) -> None:
    print("\n========== AUGMENTATION VS DETERMINISM ==========")
    image = load_rgb_image(resolve_image_path(sample["output_path"]))

    train_views = [train_tf(image) for _ in range(REPEATS)]
    distinct = sum(
        1 for i, view in enumerate(train_views)
        if all(not torch.equal(view, other) for other in train_views[:i])
    )
    print(f"Training transform: {distinct} distinct views out of {REPEATS}")
    check("Repeated training transforms produce different views", distinct > 1)

    eval_views = [eval_tf(image) for _ in range(REPEATS)]
    identical = all(torch.equal(eval_views[0], v) for v in eval_views[1:])
    print(f"Evaluation transform: {REPEATS} runs identical = {identical}")
    check("Evaluation transforms are consistent for the same image", identical)

    random_ops = [type(t).__name__ for t in eval_tf.transforms
                  if type(t).__name__.startswith(("Random", "ColorJitter"))]
    check(f"Eval pipeline contains no random ops (found: {random_ops or 'none'})",
          not random_ops)

    shown = denormalize(eval_views[0])
    print(f"Denormalized range: [{shown.min():.3f}, {shown.max():.3f}]")
    check("Denormalized tensor is within [0, 1]",
          float(shown.min()) >= 0.0 and float(shown.max()) <= 1.0)


# --------------------------------------------------
# 4. MAIN
# --------------------------------------------------

def main() -> int:
    torch.manual_seed(RANDOM_SEED)
    report_environment()

    train_records = load_manifest(TRAIN_MANIFEST)
    val_records = load_manifest(VALIDATION_MANIFEST)
    samples = select_samples(train_records, SAMPLE_COUNT)

    manifests = [TRAIN_MANIFEST, VALIDATION_MANIFEST, EXTRACTION_MANIFEST]
    hashed_files = manifests + [resolve_image_path(r["output_path"]) for r in samples]

    print("\n========== DATASET SNAPSHOT (BEFORE) ==========")
    before = snapshot(hashed_files)
    print("train/ folder: files=%d bytes=%d" % before["train_dir"])
    print("test/  folder: files=%d bytes=%d" % before["test_dir"])
    print("Hashed files (manifests + sampled images):", len(hashed_files))

    train_tf = get_train_transforms()
    eval_tf = get_eval_transforms()

    print("\nTraining pipeline:\n", train_tf)
    print("\nEvaluation pipeline:\n", eval_tf)

    check_samples(samples, train_tf, eval_tf)
    check_rgb_conversion(eval_tf, train_tf, train_records + val_records)
    check_determinism(samples[0], train_tf, eval_tf)

    print("\n========== DATASET SNAPSHOT (AFTER) ==========")
    after = snapshot(hashed_files)
    check(f"train/ folder unchanged ({after['train_dir'][0]} files)",
          before["train_dir"] == after["train_dir"])
    check(f"test/ folder unchanged ({after['test_dir'][0]} files)",
          before["test_dir"] == after["test_dir"])
    check("Manifests and sampled images unchanged (SHA-256)",
          before["hashes"] == after["hashes"])

    passed = sum(ok for _, ok in results)
    print("\n========== FINAL STATUS ==========")
    print(f"{passed}/{len(results)} checks passed")
    if passed == len(results):
        print("SUCCESS: Preprocessing validation passed.")
        return 0
    print("FAILURE: see [FAIL] lines above.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
