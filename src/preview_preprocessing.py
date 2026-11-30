"""
Visual preview of the preprocessing pipeline.

Produces two figures in reports/preprocessing/ (dataset folders are never
written to):

1. preprocessing_preview.png
   One row per sampled training image:
   original | training-augmented | evaluation-transformed

2. augmentation_variations.png
   One training image shown as the original, its evaluation view and
   several independently augmented training views.

Samples come from train_manifest.csv only (never the official test set)
and are chosen reproducibly with RANDOM_SEED = 42.

Run from the project root:
    venv\\Scripts\\python.exe src\\preview_preprocessing.py
"""

import random

import matplotlib

matplotlib.use("Agg")  # file output only; no GUI window required
import matplotlib.pyplot as plt
import torch

# Path/manifest helpers live in dataset.py (shared with the training
# pipeline); they are re-exported here for validate_preprocessing.py.
from dataset import (
    DATA_DIR,
    PROJECT_ROOT,
    TRAIN_MANIFEST,
    load_manifest,
    resolve_image_path,
)
from transforms import (
    IMAGE_SIZE,
    denormalize,
    get_eval_transforms,
    get_train_transforms,
    load_rgb_image,
)

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

REPORT_DIR = PROJECT_ROOT / "reports" / "preprocessing"
PREVIEW_PATH = REPORT_DIR / "preprocessing_preview.png"
VARIATIONS_PATH = REPORT_DIR / "augmentation_variations.png"

RANDOM_SEED = 42
SAMPLE_COUNT = 4          # rows in the side-by-side preview
AUGMENTED_VIEWS = 8       # independent augmentations of one image


# --------------------------------------------------
# 2. SAMPLING AND DISPLAY HELPERS (also used by validate_preprocessing.py)
# --------------------------------------------------

def select_samples(records: list[dict], count: int, seed: int = RANDOM_SEED) -> list[dict]:
    """Deterministically pick `count` records using a local RNG, so the
    selection does not depend on (or disturb) global random state."""
    if count > len(records):
        raise ValueError(f"Requested {count} samples from {len(records)} records")
    return random.Random(seed).sample(records, count)


def tensor_to_display(tensor: torch.Tensor):
    """Normalized [3, H, W] tensor -> [H, W, 3] numpy array in [0, 1]."""
    return denormalize(tensor).permute(1, 2, 0).cpu().numpy()


# --------------------------------------------------
# 3. FIGURES
# --------------------------------------------------

def save_side_by_side_preview(samples, train_tf, eval_tf) -> None:
    """Original | training-augmented | evaluation-transformed per sample."""
    fig, axes = plt.subplots(
        len(samples), 3,
        figsize=(12, 4.2 * len(samples)),
        squeeze=False,
    )

    column_titles = [
        "Original",
        f"Training augmented ({IMAGE_SIZE}x{IMAGE_SIZE})",
        f"Validation / test ({IMAGE_SIZE}x{IMAGE_SIZE})",
    ]

    for row, record in enumerate(samples):
        image_path = resolve_image_path(record["output_path"])
        image = load_rgb_image(image_path)  # one load, reused by all panels

        panels = [
            image,
            tensor_to_display(train_tf(image)),
            tensor_to_display(eval_tf(image)),
        ]

        for col, panel in enumerate(panels):
            ax = axes[row][col]
            ax.imshow(panel)
            ax.axis("off")
            title = column_titles[col]
            if col == 0:
                title += f" ({image.width}x{image.height})"
            ax.set_title(title, fontsize=9)

        # Class label on the left of each row
        axes[row][0].text(
            -0.04, 0.5, record["class"].replace("___", "\n"),
            transform=axes[row][0].transAxes,
            rotation=90, ha="right", va="center", fontsize=9,
        )

    fig.suptitle(
        "PlantVillage preprocessing preview (training manifest, seed 42)",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(PREVIEW_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_augmentation_variations(record, train_tf, eval_tf) -> None:
    """Show several independent random augmentations of one image."""
    image_path = resolve_image_path(record["output_path"])
    image = load_rgb_image(image_path)

    panels = [("Original", image), ("Eval transform", tensor_to_display(eval_tf(image)))]
    panels += [
        (f"Augmented view {i + 1}", tensor_to_display(train_tf(image)))
        for i in range(AUGMENTED_VIEWS)
    ]

    columns = 5
    rows = (len(panels) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 3.4 * rows), squeeze=False)

    for ax, (title, panel) in zip(axes.flat, panels):
        ax.imshow(panel)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")

    fig.suptitle(
        f"Independent training augmentations: {record['class']}",
        fontsize=12,
    )
    fig.tight_layout(h_pad=2.0)
    fig.savefig(VARIATIONS_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------
# 4. MAIN
# --------------------------------------------------

def main() -> None:
    # Seed torch so the random augmentations in the figures are reproducible.
    torch.manual_seed(RANDOM_SEED)

    records = load_manifest(TRAIN_MANIFEST)
    samples = select_samples(records, SAMPLE_COUNT)

    train_tf = get_train_transforms()
    eval_tf = get_eval_transforms()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Training manifest records:", len(records))
    print("Selected samples (seed 42):")
    for record in samples:
        print(f"  {record['class']}  |  {resolve_image_path(record['output_path']).name}")

    save_side_by_side_preview(samples, train_tf, eval_tf)
    print("Saved:", PREVIEW_PATH.relative_to(PROJECT_ROOT))

    save_augmentation_variations(samples[0], train_tf, eval_tf)
    print("Saved:", VARIATIONS_PATH.relative_to(PROJECT_ROOT))

    print("Preprocessing preview completed!")


if __name__ == "__main__":
    main()
