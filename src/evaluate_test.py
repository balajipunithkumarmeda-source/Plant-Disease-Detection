"""
Final, one-time evaluation of the SELECTED model on the official
PlantVillage test split (10,709 images, 38 classes).

This script is deliberately separate from evaluate.py (validation only):
* It evaluates only the model recorded as recommended in
  reports/evaluation/model_comparison.json, i.e. the choice made on the
  validation split BEFORE any test result existed.
* It performs inference only: no training, fine-tuning or threshold tuning.
* Test results must not feed back into model selection.

Safeguards:
* Test loader must contain exactly 10,709 samples covering all 38 classes,
  with every path under the official test/ folder.
* Class mapping comes from class_to_idx.json and must match the checkpoint.
* Every image must be predicted exactly once; any load error aborts the run
  (nothing is skipped).
* SHA-256 of the checkpoint and all three manifests, plus the test folder's
  file count/size, are compared before and after.
* Existing results are not overwritten unless --overwrite is given.

Outputs (reports/evaluation/official_test/):
    test_metrics.json, classification_report.csv, classification_report.txt,
    confusion_matrix.csv, confusion_matrix.png, misclassified.csv

Run from the project root:
    venv\\Scripts\\python.exe src\\evaluate_test.py
"""

from pathlib import Path
import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch

from dataloader import create_dataloaders
from dataset import (
    DATA_DIR,
    EXTRACTION_MANIFEST,
    NUM_CLASSES,
    PROJECT_ROOT,
    TRAIN_MANIFEST,
    VALIDATION_MANIFEST,
)
from evaluate import (
    MODEL_LABELS,
    classification_metrics,
    display_path,
    load_checkpoint_model,
    predict,
    save_classification_outputs,
)
from validate_preprocessing import directory_summary, sha256

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

SELECTION_RECORD = PROJECT_ROOT / "reports" / "evaluation" / "model_comparison.json"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "evaluation" / "official_test"
EXPECTED_TEST_SAMPLES = 10709
MIN_BATCH_SIZE = 1


def fail(message: str) -> int:
    print(f"[ABORT] {message}")
    return 1


def integrity_snapshot(checkpoint: Path) -> dict:
    files = [checkpoint, TRAIN_MANIFEST, VALIDATION_MANIFEST, EXTRACTION_MANIFEST]
    return {
        "sha256": {display_path(p): sha256(p) for p in files},
        "test_folder_files_bytes": directory_summary(DATA_DIR / "test"),
    }


# --------------------------------------------------
# 2. MAIN
# --------------------------------------------------

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="One-time official test-set evaluation.")
    p.add_argument("--batch-size", type=int, default=32,
                   help="halved automatically on CUDA out-of-memory")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--overwrite", action="store_true",
                   help="replace an existing official_test report")
    args = p.parse_args(argv)

    # ---------- Selection must already be fixed (validation-based) ----------
    if not SELECTION_RECORD.is_file():
        return fail(f"{display_path(SELECTION_RECORD)} not found. Run evaluate.py "
                    "(validation) to select a model first.")
    selection = json.loads(SELECTION_RECORD.read_text(encoding="utf-8"))
    model_name = selection["recommended"]
    checkpoint = CHECKPOINT_DIR / model_name / "best.pt"
    val_metrics = selection["models"][model_name]

    if (OUTPUT_DIR / "test_metrics.json").exists() and not args.overwrite:
        return fail(f"{display_path(OUTPUT_DIR / 'test_metrics.json')} already exists. "
                    "The official test evaluation is meant to run once; use --overwrite "
                    "only to regenerate the same report.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Selected model (validation macro F1 {val_metrics['f1_macro']:.4f}): "
          f"{MODEL_LABELS[model_name]}")
    print(f"Checkpoint: {display_path(checkpoint)}")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda"
                                 else "") + f" | mixed precision: {device.type == 'cuda'}")

    before = integrity_snapshot(checkpoint)
    model, ckpt = load_checkpoint_model(checkpoint, device)   # verifies class mapping
    model.eval()
    classes = ckpt["classes"]

    # ---------- Build and verify the official test loader ----------
    batch_size = args.batch_size
    loaders = create_dataloaders(batch_size=batch_size, num_workers=args.num_workers)
    test_ds = loaders.test.dataset

    test_dir = os.path.normcase(str(DATA_DIR / "test"))
    test_labels = {label for _, label in test_ds.samples}
    checks = {
        f"test samples == {EXPECTED_TEST_SAMPLES}": len(test_ds) == EXPECTED_TEST_SAMPLES,
        f"all {NUM_CLASSES} classes present": test_labels == set(range(NUM_CLASSES)),
        "class mapping identical to checkpoint": loaders.class_to_idx == ckpt["class_to_idx"],
        "all paths under official test/ folder": all(
            os.path.normcase(path).startswith(test_dir) for path, _ in test_ds.samples),
        "test loader not shuffled": not isinstance(
            loaders.test.sampler, torch.utils.data.RandomSampler),
    }
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    if not all(checks.values()):
        return fail("test set verification failed; nothing was evaluated.")

    # ---------- Inference (restart the full pass with a smaller batch on OOM) ----------
    test_loader = loaders.test
    while True:
        try:
            print(f"\nEvaluating {len(test_ds)} test images "
                  f"(batch size {batch_size}, {args.num_workers} workers)...")
            start = time.perf_counter()
            y_true, y_pred, test_loss, img_per_s = predict(model, test_loader, device)
            elapsed = time.perf_counter() - start
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch_size // 2 < MIN_BATCH_SIZE:
                return fail("CUDA out of memory even at batch size 1. Close other GPU "
                            "applications or run on CPU.")
            batch_size //= 2
            print(f"CUDA out of memory; restarting the whole pass with batch size {batch_size}")
            test_loader = torch.utils.data.DataLoader(
                test_ds, batch_size=batch_size, shuffle=False,
                num_workers=args.num_workers, pin_memory=device.type == "cuda")

    expected_true = np.array([label for _, label in test_ds.samples])
    if len(y_true) != len(test_ds) or not np.array_equal(y_true, expected_true):
        return fail(f"predicted {len(y_true)} images, expected {len(test_ds)} in manifest "
                    "order; refusing to report partial results.")

    # ---------- Metrics and reports ----------
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics = classification_metrics(y_true, y_pred, NUM_CLASSES)
    label = MODEL_LABELS[model_name]
    report = save_classification_outputs(
        y_true, y_pred, classes, OUTPUT_DIR,
        f"{label}: OFFICIAL TEST confusion matrix ({metrics['errors']} errors / "
        f"{len(y_true)} images, accuracy {metrics['accuracy']:.2%})")

    with open(OUTPUT_DIR / "misclassified.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_path", "true_class", "predicted_class"])
        for index in np.flatnonzero(y_true != y_pred):
            writer.writerow([display_path(Path(test_ds.samples[index][0])),
                             classes[y_true[index]], classes[y_pred[index]]])

    after = integrity_snapshot(checkpoint)
    unchanged = before == after

    test_metrics = {
        "model": model_name,
        "checkpoint": display_path(checkpoint),
        "checkpoint_sha256": before["sha256"][display_path(checkpoint)],
        "checkpoint_epoch": ckpt["epoch"],
        "split": "official_test",
        "samples": int(len(y_true)),
        "num_classes": NUM_CLASSES,
        **metrics,
        "test_loss": test_loss,
        "per_class": {cls: {k: report[cls][k] for k in
                            ("precision", "recall", "f1-score", "support")} for cls in classes},
        "validation_reference": {k: val_metrics[k] for k in
                                 ("accuracy", "f1_macro", "f1_weighted", "errors", "samples")},
        "batch_size": batch_size,
        "mixed_precision": device.type == "cuda",
        "device": str(device),
        "evaluation_seconds": round(elapsed, 1),
        "images_per_second": round(img_per_s, 1),
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "integrity_unchanged": unchanged,
        "note": "Final benchmark result. Model was selected on the validation split; "
                "these test results must not be used for further model selection.",
    }
    (OUTPUT_DIR / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2),
                                                  encoding="utf-8")

    # ---------- Summary ----------
    print("\n========== OFFICIAL TEST RESULTS ==========")
    print(f"Accuracy:          {metrics['accuracy']:.4f}  "
          f"({metrics['correct']} correct, {metrics['errors']} incorrect of {len(y_true)})")
    print(f"Macro    P/R/F1:   {metrics['precision_macro']:.4f} / "
          f"{metrics['recall_macro']:.4f} / {metrics['f1_macro']:.4f}")
    print(f"Weighted P/R/F1:   {metrics['precision_weighted']:.4f} / "
          f"{metrics['recall_weighted']:.4f} / {metrics['f1_weighted']:.4f}")
    print(f"Test loss:         {test_loss:.4f}")
    print(f"Validation ref.:   accuracy {val_metrics['accuracy']:.4f}, "
          f"macro F1 {val_metrics['f1_macro']:.4f}")
    worst = sorted(classes, key=lambda c: report[c]["f1-score"])[:5]
    print("Lowest per-class F1: " + ", ".join(
        f"{c} ({report[c]['f1-score']:.3f})" for c in worst))
    print(f"Inference time:    {elapsed:.1f}s ({img_per_s:.0f} img/s, batch {batch_size})")
    print(f"[{'PASS' if unchanged else 'FAIL'}] checkpoint, manifests and test folder unchanged")
    print(f"Reports -> {display_path(OUTPUT_DIR)}")
    return 0 if unchanged else 1


if __name__ == "__main__":
    sys.exit(main())
