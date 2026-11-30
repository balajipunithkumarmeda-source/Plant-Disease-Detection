"""
Single-image inference for the selected EfficientNet-B0 plant disease model.

    from predict import get_predictor

    predictor = get_predictor()                 # loads the model once
    result = predictor.predict("leaf.jpg")      # path, bytes, file object or PIL image
    print(result.crop, result.disease, result.confidence)
    for p in result.top_k:
        print(p.label, p.confidence)

Command line:
    venv\\Scripts\\python.exe src\\predict.py path\\to\\leaf.jpg

Pipeline: open image safely -> convert to RGB -> get_eval_transforms()
(resize 224x224, ImageNet normalization; identical to validation/test) ->
EfficientNet-B0 forward pass without gradients -> softmax -> top-k.

Confidence is the model's softmax score: a relative score among the 38
PlantVillage classes, NOT a calibrated probability or a diagnosis. The model
always picks one of its 38 classes, even for images that are not leaves.

Only the checkpoint and class_to_idx.json are needed at runtime; the dataset
folders are never read, and neither file is modified.
"""

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import io
import json
import sys
import time
from typing import BinaryIO, Union

import torch
from PIL import Image, UnidentifiedImageError

from dataset import CLASS_MAPPING_PATH, PROJECT_ROOT
from models import build_model
from transforms import ConvertToRGB, get_eval_transforms

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "efficientnet_b0" / "best.pt"
TOP_K = 3
SUPPORTED_FORMATS = {"JPEG", "PNG"}         # what the app accepts (.jpg/.jpeg/.png)
MAX_IMAGE_PIXELS = 40_000_000               # reject absurdly large uploads

# Display-only fixes for raw PlantVillage folder names (labels are unchanged).
CROP_DISPLAY = {"Pepper, bell": "Bell pepper"}
DISEASE_DISPLAY = {
    "Haunglongbing (Citrus greening)": "Huanglongbing (Citrus greening)",  # dataset typo
    "Spider mites Two-spotted spider mite": "Spider mites (Two-spotted spider mite)",
    "Cercospora leaf spot Gray leaf spot": "Cercospora leaf spot (Gray leaf spot)",
}

ImageInput = Union[str, Path, bytes, BinaryIO, Image.Image]


class InvalidImageError(ValueError):
    """The input could not be read as a supported image."""


# --------------------------------------------------
# 2. RESULT TYPES AND LABEL PARSING
# --------------------------------------------------

@dataclass(frozen=True)
class ClassScore:
    label: str          # raw class label, e.g. "Tomato___Late_blight"
    crop: str           # "Tomato"
    disease: str        # "Late blight" or "Healthy"
    is_healthy: bool
    confidence: float   # softmax score in [0, 1]


@dataclass(frozen=True)
class PredictionResult:
    top_k: list[ClassScore]
    image_size: tuple[int, int]     # original (width, height)
    image_mode: str                 # original colour mode, e.g. "RGBA"
    device: str
    inference_ms: float
    probabilities: list[float] = field(repr=False)   # all 38 scores, class-index order

    # Convenience accessors for the top prediction
    @property
    def label(self) -> str:
        return self.top_k[0].label

    @property
    def crop(self) -> str:
        return self.top_k[0].crop

    @property
    def disease(self) -> str:
        return self.top_k[0].disease

    @property
    def is_healthy(self) -> bool:
        return self.top_k[0].is_healthy

    @property
    def confidence(self) -> float:
        return self.top_k[0].confidence


def parse_label(label: str) -> tuple[str, str, bool]:
    """Split "Crop___Disease" into readable (crop, disease, is_healthy).

    Examples:
        "Corn_(maize)___Common_rust_"   -> ("Corn (maize)", "Common rust", False)
        "Pepper,_bell___healthy"        -> ("Bell pepper", "Healthy", True)
    """
    if "___" not in label:
        raise ValueError(f"Unexpected class label format: {label!r}")
    raw_crop, raw_disease = label.split("___", 1)

    def clean(text: str) -> str:
        return " ".join(text.replace("_", " ").split())

    crop = clean(raw_crop)
    crop = CROP_DISPLAY.get(crop, crop)
    disease = clean(raw_disease)
    is_healthy = disease.lower() == "healthy"
    if is_healthy:
        disease = "Healthy"
    else:
        disease = DISEASE_DISPLAY.get(disease, disease)
        disease = disease[0].upper() + disease[1:]
    return crop, disease, is_healthy


# --------------------------------------------------
# 3. IMAGE LOADING
# --------------------------------------------------

def open_image(source: ImageInput) -> tuple[Image.Image, tuple[int, int], str]:
    """Open and fully decode an image; return (RGB image, original size, original mode).

    Raises InvalidImageError with a user-readable message for missing files,
    empty input, non-image data, unsupported formats, corrupt/truncated files
    and oversized images.
    """
    if isinstance(source, Image.Image):
        image = source
        image.load()
        return ConvertToRGB()(image), image.size, image.mode

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise InvalidImageError(f"File not found: {path}")
        data = path.read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        data = bytes(source)
    elif hasattr(source, "read"):
        data = source.read()
    else:
        raise InvalidImageError(f"Unsupported input type: {type(source).__name__}")

    if not data:
        raise InvalidImageError("The file is empty.")

    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in SUPPORTED_FORMATS:
                raise InvalidImageError(
                    f"Unsupported image format '{image.format}'. Please upload a JPG or PNG.")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise InvalidImageError(
                    f"Image is too large ({image.width}x{image.height}). "
                    "Please upload an image under 40 megapixels.")
            image.load()                      # full decode: catches truncated files
            return ConvertToRGB()(image), image.size, image.mode
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError):
        raise InvalidImageError("The file is not a readable image. Please upload a JPG or PNG.")
    except (OSError, SyntaxError, ValueError) as error:
        raise InvalidImageError(f"The image appears to be corrupt or truncated ({error}).")


# --------------------------------------------------
# 4. PREDICTOR
# --------------------------------------------------

class PlantDiseasePredictor:
    """Loads the checkpoint once and serves predictions for single images."""

    def __init__(self, checkpoint_path: Path = DEFAULT_CHECKPOINT,
                 mapping_path: Path = CLASS_MAPPING_PATH, device: str | None = None):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        for required in (self.checkpoint_path, Path(mapping_path)):
            if not required.is_file():
                raise FileNotFoundError(f"Required model file not found: {required}")

        mapping = json.loads(Path(mapping_path).read_text(encoding="utf-8"))
        self.class_to_idx: dict[str, int] = mapping["class_to_idx"]
        self.classes: list[str] = sorted(self.class_to_idx, key=self.class_to_idx.get)

        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        if ckpt["class_to_idx"] != self.class_to_idx:
            raise ValueError("Checkpoint class mapping does not match class_to_idx.json")
        self.model_name: str = ckpt["model_name"]
        self.checkpoint_epoch: int = ckpt["epoch"]

        model = build_model(self.model_name, num_classes=ckpt["num_classes"], pretrained=False)
        model.load_state_dict(ckpt["model_state"])
        self.model = model.to(self.device).eval()
        self.transform = get_eval_transforms()
        self._parsed = {label: parse_label(label) for label in self.classes}

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @torch.inference_mode()
    def predict(self, source: ImageInput, top_k: int = TOP_K) -> PredictionResult:
        """Predict the disease class of one leaf image."""
        rgb, size, mode = open_image(source)
        start = time.perf_counter()
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)
        logits = self.model(tensor)                       # full fp32 for stable scores
        probs = torch.softmax(logits.float(), dim=1)[0].cpu()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000

        if not torch.isfinite(probs).all():
            raise RuntimeError("Model produced non-finite scores for this image.")

        scores, indices = probs.topk(min(top_k, self.num_classes))
        top = []
        for score, index in zip(scores.tolist(), indices.tolist()):
            label = self.classes[index]
            crop, disease, healthy = self._parsed[label]
            top.append(ClassScore(label, crop, disease, healthy, score))

        return PredictionResult(top_k=top, image_size=size, image_mode=mode,
                                device=str(self.device), inference_ms=elapsed_ms,
                                probabilities=probs.tolist())


@lru_cache(maxsize=2)
def get_predictor(device: str | None = None) -> PlantDiseasePredictor:
    """Process-wide cached predictor (the model is loaded only once)."""
    return PlantDiseasePredictor(device=device)


# --------------------------------------------------
# 5. COMMAND LINE
# --------------------------------------------------

def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("Usage: python src/predict.py <image.jpg|png>")
        return 2
    try:
        result = get_predictor().predict(argv[0])
    except InvalidImageError as error:
        print(f"Invalid image: {error}")
        return 1
    print(f"Crop: {result.crop} | Condition: {result.disease} | "
          f"confidence {result.confidence:.2%} | {result.device}, {result.inference_ms:.0f} ms")
    for rank, p in enumerate(result.top_k, start=1):
        print(f"  {rank}. {p.crop} - {p.disease}: {p.confidence:.2%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
