"""
Validation checks for the inference pipeline in predict.py.

Uses images from the VALIDATION manifest only; the official test set is
never read here.

Run from the project root:
    venv\\Scripts\\python.exe src\\test_predict.py

Exits with status 1 if any check fails.
"""

import io
import math
import random
import sys
import time

import torch
from PIL import Image

from dataset import CLASS_MAPPING_PATH, VALIDATION_MANIFEST, load_manifest, resolve_image_path
from predict import (
    DEFAULT_CHECKPOINT,
    InvalidImageError,
    PlantDiseasePredictor,
    get_predictor,
    parse_label,
)
from validate_preprocessing import sha256

RANDOM_SEED = 42
SANITY_SAMPLES = 100
REPEATS = 5

results: list[tuple[str, bool]] = []


def check(name: str, passed: bool, detail: str = "") -> None:
    results.append((name, bool(passed)))
    print(f"[{'PASS' if passed else 'FAIL'}] {name}" + (f" ({detail})" if detail else ""))


def to_bytes(image: Image.Image, fmt: str) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def scores_valid(result) -> bool:
    probs = result.probabilities
    return (all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in probs)
            and abs(sum(probs) - 1.0) < 1e-4
            and all(0.0 <= p.confidence <= 1.0 for p in result.top_k))


def main() -> int:
    hashes_before = {p: sha256(p) for p in (DEFAULT_CHECKPOINT, CLASS_MAPPING_PATH)}

    # ---------- 1-2: model loading ----------
    print("========== MODEL ==========")
    start = time.perf_counter()
    predictor = get_predictor()
    load_s = time.perf_counter() - start
    print(f"Loaded {predictor.model_name} (epoch {predictor.checkpoint_epoch}) on "
          f"{predictor.device} in {load_s:.1f}s; CUDA available: {torch.cuda.is_available()}")
    check("Model loads successfully", predictor.model is not None)
    check("Model is cached (second get_predictor() returns same object)",
          get_predictor() is predictor)
    out_features = predictor.model.classifier[-1].out_features
    check("Exactly 38 output classes", predictor.num_classes == 38 and out_features == 38,
          f"mapping {predictor.num_classes}, classifier {out_features}")

    # ---------- label parsing for every class ----------
    print("\n========== LABEL PARSING ==========")
    parsed = {label: parse_label(label) for label in predictor.classes}
    for label in ("Corn_(maize)___Common_rust_", "Pepper,_bell___healthy",
                  "Orange___Haunglongbing_(Citrus_greening)",
                  "Tomato___Spider_mites Two-spotted_spider_mite"):
        print(f"  {label:<48} -> {parsed[label]}")
    healthy = sum(1 for _, _, h in parsed.values() if h)
    check("All 38 labels parse into non-empty crop/disease",
          all(c and d and "_" not in c + d for c, d, _ in parsed.values()),
          f"{healthy} healthy, {38 - healthy} disease classes")

    # ---------- 3, 5, 6: valid RGB image ----------
    print("\n========== VALID RGB IMAGE ==========")
    records = load_manifest(VALIDATION_MANIFEST)
    sample = random.Random(RANDOM_SEED).sample(records, SANITY_SAMPLES)
    first_path = resolve_image_path(sample[0]["output_path"])
    result = predictor.predict(first_path)
    print(f"True: {sample[0]['class']} | predicted: {result.label} "
          f"({result.confidence:.4f}) in {result.inference_ms:.1f} ms on {result.device}")
    for rank, p in enumerate(result.top_k, 1):
        print(f"  {rank}. {p.crop} - {p.disease}: {p.confidence:.6f}")
    check("Valid RGB image produces a prediction", result.label in predictor.class_to_idx)
    confs = [p.confidence for p in result.top_k]
    check("Top-3 returned: 3 distinct classes, sorted, top-1 matches argmax",
          len(result.top_k) == 3 and len({p.label for p in result.top_k}) == 3
          and confs == sorted(confs, reverse=True)
          and result.label == predictor.classes[max(range(38), key=result.probabilities.__getitem__)])
    check("Scores finite, in [0, 1] and summing to 1", scores_valid(result))

    # ---------- 4: colour modes ----------
    print("\n========== COLOUR MODES ==========")
    base = Image.open(first_path)
    base.load()
    rgba = base.convert("RGBA")
    rgba.putalpha(200)
    variants = {
        "RGBA PNG": to_bytes(rgba, "PNG"),
        "Grayscale (L) PNG": to_bytes(base.convert("L"), "PNG"),
        "Palette (P) PNG": to_bytes(base.convert("P"), "PNG"),
        "RGB JPEG bytes": to_bytes(base, "JPEG"),
        "PIL RGBA object": rgba,
    }
    for name, data in variants.items():
        r = predictor.predict(data)
        print(f"  {name:<18} mode={r.image_mode:<4} -> {r.label} ({r.confidence:.4f})")
        check(f"{name} handled", scores_valid(r) and len(r.top_k) == 3)

    # ---------- 7: determinism ----------
    print("\n========== REPEATABILITY ==========")
    runs = [predictor.predict(first_path).probabilities for _ in range(REPEATS)]
    identical = all(r == runs[0] for r in runs[1:])
    check(f"Same image -> identical scores over {REPEATS} runs", identical)

    # ---------- 8: CPU inference ----------
    print("\n========== CPU INFERENCE ==========")
    cpu = PlantDiseasePredictor(device="cpu")
    cpu_result = cpu.predict(first_path)
    max_diff = max(abs(a - b) for a, b in zip(cpu_result.probabilities, result.probabilities))
    print(f"CPU: {cpu_result.label} ({cpu_result.confidence:.4f}) in "
          f"{cpu_result.inference_ms:.1f} ms; max |CPU - {predictor.device}| score diff {max_diff:.2e}")
    check("CPU inference works and matches the default device",
          cpu_result.label == result.label and max_diff < 1e-3 and scores_valid(cpu_result))

    # ---------- 9: invalid inputs ----------
    print("\n========== INVALID INPUTS ==========")
    jpeg = to_bytes(base, "JPEG")
    invalid = {
        "random bytes": bytes(random.Random(0).getrandbits(8) for _ in range(2048)),
        "text file": b"this is not an image",
        "empty file": b"",
        "truncated JPEG": jpeg[: len(jpeg) // 2],
        "unsupported GIF": to_bytes(base, "GIF"),
        "missing path": first_path.with_name("does_not_exist.jpg"),
        "wrong input type": 12345,
    }
    for name, data in invalid.items():
        try:
            predictor.predict(data)
            check(f"{name} rejected", False, "no error raised")
        except InvalidImageError as error:
            check(f"{name} rejected with clear error", bool(str(error)), str(error))

    # ---------- sanity: accuracy on validation images ----------
    print("\n========== VALIDATION SANITY CHECK ==========")
    start = time.perf_counter()
    correct = sum(predictor.predict(resolve_image_path(r["output_path"])).label == r["class"]
                  for r in sample)
    elapsed = time.perf_counter() - start
    print(f"{correct}/{SANITY_SAMPLES} validation images correct; "
          f"{elapsed / SANITY_SAMPLES * 1000:.1f} ms per image end-to-end")
    check("Predictor reproduces validation-level accuracy (>= 97/100)", correct >= 97)

    # ---------- integrity ----------
    unchanged = all(sha256(p) == h for p, h in hashes_before.items())
    check("Checkpoint and class_to_idx.json unchanged (SHA-256)", unchanged)

    passed = sum(ok for _, ok in results)
    print(f"\n========== FINAL STATUS ==========\n{passed}/{len(results)} checks passed")
    print("SUCCESS: inference pipeline validated." if passed == len(results)
          else "FAILURE: see [FAIL] lines above.")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
