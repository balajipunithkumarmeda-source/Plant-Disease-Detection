"""
Reusable image preprocessing for PlantVillage disease classification.

This module is the single source of truth for how images are turned into
model-ready tensors. It is shared by the custom CNN baseline and the
EfficientNet-B0 transfer-learning model, and is designed to be imported
later by a PyTorch Dataset:

    from transforms import get_train_transforms, get_eval_transforms

    train_tf = get_train_transforms()   # training split ONLY
    eval_tf = get_eval_transforms()     # validation and official test splits

Design notes
------------
* Augmentation is confined to get_train_transforms(). Validation and test
  images always go through the deterministic get_eval_transforms().
* Both pipelines share the same RGB conversion, resize and normalization
  steps (built once in _resize_step / _tensor_steps) so they can never drift
  apart.
* ImageNet statistics are used for both models: they are required for the
  pretrained EfficientNet-B0 and are a reasonable, consistent choice for the
  CNN trained from scratch.
* Every step is a picklable object (no lambdas), so the pipelines work with
  DataLoader(num_workers > 0) on Windows, which uses process spawning.
"""

from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms as T

# --------------------------------------------------
# 1. PREPROCESSING CONFIGURATION
# --------------------------------------------------

IMAGE_SIZE = 224

# Bilinear interpolation with antialiasing: the standard choice for
# classification models (and the interpolation used by torchvision's
# EfficientNet-B0 weights). Source images are 256x256, so the resize is a
# mild downscale that preserves the square aspect ratio.
INTERPOLATION = T.InterpolationMode.BILINEAR

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Training augmentation parameters
HORIZONTAL_FLIP_PROB = 0.5
ROTATION_DEGREES = 15          # samples an angle uniformly from [-15, +15]
BRIGHTNESS = 0.15
CONTRAST = 0.15
SATURATION = 0.10


# --------------------------------------------------
# 2. SAFE IMAGE LOADING
# --------------------------------------------------

class ConvertToRGB:
    """Convert a PIL image to 3-channel RGB (handles RGBA, L, P, CMYK).

    Implemented as a small class rather than a lambda so that the
    transform pipeline remains picklable for multi-process DataLoaders.
    """

    def __call__(self, image: Image.Image) -> Image.Image:
        if not isinstance(image, Image.Image):
            raise TypeError(
                f"ConvertToRGB expects a PIL image, got {type(image).__name__}"
            )
        return image if image.mode == "RGB" else image.convert("RGB")

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"


def load_rgb_image(image_path: Path) -> Image.Image:
    """Open an image read-only and return a fully loaded RGB copy.

    The file handle is closed before returning, and the original file on
    disk is never modified.

    Raises:
        FileNotFoundError: if the path does not exist.
        ValueError: if the file is not a readable image.
    """
    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    try:
        with Image.open(image_path) as image:
            # convert() forces a full decode and always returns a new
            # in-memory image (even for RGB input), so nothing refers back
            # to the file after the handle is closed.
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(f"Could not read image {image_path}: {error}") from error


# --------------------------------------------------
# 3. SHARED PIPELINE STEPS
# --------------------------------------------------

def _resize_step() -> T.Resize:
    """Resize to IMAGE_SIZE x IMAGE_SIZE with consistent interpolation."""
    return T.Resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=INTERPOLATION,
        antialias=True,
    )


def _tensor_steps() -> list:
    """PIL -> float32 tensor in [0, 1] -> ImageNet-normalized tensor."""
    return [
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]


# --------------------------------------------------
# 4. PUBLIC TRANSFORM FACTORIES
# --------------------------------------------------

def get_train_transforms() -> T.Compose:
    """Return the stochastic training pipeline (training split only).

    Output: torch.float32 tensor of shape [3, 224, 224].
    """
    return T.Compose([
        ConvertToRGB(),
        _resize_step(),
        T.RandomHorizontalFlip(p=HORIZONTAL_FLIP_PROB),
        # Corners exposed by rotation are filled with black (fill=0).
        T.RandomRotation(degrees=ROTATION_DEGREES, interpolation=INTERPOLATION),
        T.ColorJitter(
            brightness=BRIGHTNESS,
            contrast=CONTRAST,
            saturation=SATURATION,
        ),
        *_tensor_steps(),
    ])


def get_eval_transforms() -> T.Compose:
    """Return the deterministic pipeline for validation and testing.

    No random operations: the same image always yields the same tensor.
    Output: torch.float32 tensor of shape [3, 224, 224].
    """
    return T.Compose([
        ConvertToRGB(),
        _resize_step(),
        *_tensor_steps(),
    ])


# --------------------------------------------------
# 5. VISUALIZATION HELPER
# --------------------------------------------------

def denormalize(tensor: torch.Tensor) -> torch.Tensor:
    """Undo ImageNet normalization for display.

    Accepts a [3, H, W] or [N, 3, H, W] tensor and returns a new tensor
    clamped to the valid [0, 1] display range. The input is not modified.
    """
    if tensor.ndim not in (3, 4) or tensor.shape[-3] != 3:
        raise ValueError(
            f"Expected a [3, H, W] or [N, 3, H, W] tensor, got {tuple(tensor.shape)}"
        )

    mean = torch.tensor(IMAGENET_MEAN, dtype=tensor.dtype, device=tensor.device)
    std = torch.tensor(IMAGENET_STD, dtype=tensor.dtype, device=tensor.device)

    return (tensor * std.view(3, 1, 1) + mean.view(3, 1, 1)).clamp(0.0, 1.0)
