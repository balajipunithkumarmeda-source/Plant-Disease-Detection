"""
Evaluate trained models on the VALIDATION split and compare them.

Model selection policy: this script only ever loads validation_manifest.csv.
It has no option to evaluate the official test set, which is reserved for
the single final benchmark run of the chosen model.

For each model (checkpoints/<model>/best.pt) it writes to
reports/evaluation/<model>/:
    metrics.json                 accuracy, macro/weighted precision, recall, F1
    classification_report.txt    per-class report (sklearn)
    classification_report.csv    the same, machine-readable
    confusion_matrix.csv         raw counts (rows = true, cols = predicted)
    confusion_matrix.png         row-normalized heatmap with counts
    training_curves.png          loss and accuracy per epoch

and, when more than one model is evaluated, to reports/evaluation/:
    model_comparison.json / model_comparison.md / validation_accuracy_comparison.png

Run from the project root:
    venv\\Scripts\\python.exe src\\evaluate.py
    venv\\Scripts\\python.exe src\\evaluate.py --models custom_cnn
"""

from pathlib import Path
import argparse
import csv
import json
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from dataset import PROJECT_ROOT, VALIDATION_MANIFEST, PlantDiseaseDataset, load_class_mapping
from models import MODEL_NAMES, build_model, count_parameters
from transforms import get_eval_transforms

# --------------------------------------------------
# 1. STYLE (reference palette: categorical slots 1-2, blue sequential ramp)
# --------------------------------------------------

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue_seq", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#1757ac", "#0e3d7e"])
MODEL_COLORS = {"custom_cnn": BLUE, "efficientnet_b0": ORANGE}
MODEL_LABELS = {"custom_cnn": "Custom CNN", "efficientnet_b0": "EfficientNet-B0"}


def display_path(path: Path) -> str:
    """Project-relative path when possible, otherwise absolute."""
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path.resolve())


def style_axes(ax) -> None:
    ax.set_facecolor("white")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)


# --------------------------------------------------
# 2. LOADING AND PREDICTION
# --------------------------------------------------

def load_checkpoint_model(checkpoint_path: Path, device: torch.device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. Train the model first with src/train.py.")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)

    expected = load_class_mapping()
    if ckpt["class_to_idx"] != expected:
        raise ValueError(f"{checkpoint_path}: class mapping differs from class_to_idx.json")

    model = build_model(ckpt["model_name"], ckpt["num_classes"], pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), ckpt


@torch.no_grad()
def predict(model, loader, device):
    """Return (true labels, predicted labels, mean loss, images/s)."""
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    use_amp = device.type == "cuda"
    y_true, y_pred, loss_sum = [], [], 0.0
    start = time.perf_counter()
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
        loss_sum += criterion(logits.float(), labels).item()
        y_true.append(labels.cpu())
        y_pred.append(logits.argmax(1).cpu())
    elapsed = time.perf_counter() - start
    y_true, y_pred = torch.cat(y_true).numpy(), torch.cat(y_pred).numpy()
    return y_true, y_pred, loss_sum / len(y_true), len(y_true) / elapsed


# --------------------------------------------------
# 3. FIGURES
# --------------------------------------------------

def plot_confusion_matrix(cm: np.ndarray, classes: list[str], title: str, path: Path) -> None:
    """Row-normalized heatmap (colour = recall share); every non-zero cell is
    labelled with its raw count so small error counts stay readable."""
    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)

    fig, ax = plt.subplots(figsize=(17, 15))
    image = ax.imshow(norm, cmap=SEQUENTIAL, vmin=0, vmax=1)
    for i, j in zip(*np.nonzero(cm)):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=6,
                color="white" if norm[i, j] > 0.55 else INK)

    short = [c.replace("___", ": ").replace("_", " ") for c in classes]
    ax.set_xticks(range(len(classes)), short, rotation=90, fontsize=7, color=INK_2)
    ax.set_yticks(range(len(classes)), short, fontsize=7, color=INK_2)
    ax.set_xlabel("Predicted class", color=INK_2)
    ax.set_ylabel("True class", color=INK_2)
    ax.set_title(title, color=INK, fontsize=13, loc="left")
    for spine in ax.spines.values():
        spine.set_color(AXIS)
    bar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.01)
    bar.set_label("Share of true class (row-normalized)", color=INK_2)
    bar.ax.tick_params(colors=INK_2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_training_curves(history: list[dict], best_epoch: int, title: str, path: Path) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    for ax, metric, ylabel in [(axes[0], "loss", "Cross-entropy loss"),
                               (axes[1], "acc", "Accuracy")]:
        style_axes(ax)
        for split, color, dash, name in [("train", BLUE, "--", "Training"),
                                         ("val", ORANGE, "-", "Validation")]:
            values = [h[f"{split}_{metric}"] for h in history]
            ax.plot(epochs, values, color=color, linestyle=dash, linewidth=2,
                    marker="o", markersize=4, label=name)
            # Identity comes from the legend + line style (dashed vs solid);
            # end-of-line labels collided once the curves converged.
        ax.axvline(best_epoch, color=AXIS, linewidth=1, linestyle=":")
        # Left of the marker line, so it never collides with the end-of-line labels.
        ax.annotate(f"best (epoch {best_epoch})", (best_epoch, ax.get_ylim()[1]),
                    xytext=(-4, -12), textcoords="offset points", fontsize=8,
                    color=INK_2, ha="right")

        # Mark stage boundaries (EfficientNet frozen -> fine-tune)
        for prev, cur in zip(history, history[1:]):
            if prev["stage"] != cur["stage"]:
                ax.axvspan(cur["epoch"] - 0.5, epochs[-1] + 0.5, color="#f9f9f9", zorder=0)
                ax.annotate(cur["stage"].replace("_", " "), (cur["epoch"] - 0.4, ax.get_ylim()[0]),
                            xytext=(0, 6), textcoords="offset points", fontsize=8, color=INK_2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_xticks(epochs)
        ax.set_xlim(epochs[0] - 0.5, epochs[-1] + 1.5)
        ax.legend(frameon=False, fontsize=9, loc="best")

    fig.suptitle(title, color=INK, fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_validation_comparison(results: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    style_axes(ax)
    for name, res in results.items():
        history = res["history"]
        epochs = [h["epoch"] for h in history]
        values = [h["val_acc"] for h in history]
        ax.plot(epochs, values, color=MODEL_COLORS[name], linewidth=2, marker="o",
                markersize=4, label=MODEL_LABELS[name])
        ax.annotate(f"{MODEL_LABELS[name]} {max(values):.2%}", (epochs[-1], values[-1]),
                    xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=9, color=INK_2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_xlim(right=ax.get_xlim()[1] + 2.5)
    ax.set_title("Validation accuracy per epoch", color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# --------------------------------------------------
# 4. EVALUATE ONE MODEL
# --------------------------------------------------

def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> dict:
    """Accuracy, macro/weighted precision-recall-F1 and correct/error counts."""
    labels = list(range(num_classes))
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0)
    p_w, r_w, f_w, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    errors = int((y_true != y_pred).sum())
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": p_macro, "recall_macro": r_macro, "f1_macro": f_macro,
        "precision_weighted": p_w, "recall_weighted": r_w, "f1_weighted": f_w,
        "correct": int(len(y_true) - errors),
        "errors": errors,
    }


def save_classification_outputs(y_true, y_pred, classes: list[str], out: Path,
                                cm_title: str) -> dict:
    """Write classification_report.txt/.csv, confusion_matrix.csv/.png to `out`
    and return sklearn's per-class report dict."""
    labels = list(range(len(classes)))
    report_txt = classification_report(y_true, y_pred, labels=labels, target_names=classes,
                                       digits=4, zero_division=0)
    (out / "classification_report.txt").write_text(report_txt, encoding="utf-8")
    report = classification_report(y_true, y_pred, labels=labels, target_names=classes,
                                   output_dict=True, zero_division=0)
    with open(out / "classification_report.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["class", "precision", "recall", "f1-score", "support"])
        for cls in classes + ["macro avg", "weighted avg"]:
            row = report[cls]
            writer.writerow([cls, f"{row['precision']:.4f}", f"{row['recall']:.4f}",
                             f"{row['f1-score']:.4f}", int(row["support"])])

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    with open(out / "confusion_matrix.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["true \\ predicted"] + classes)
        for cls, row in zip(classes, cm):
            writer.writerow([cls] + row.tolist())

    plot_confusion_matrix(cm, classes, cm_title, out / "confusion_matrix.png")
    return report


def evaluate_model(name: str, args, device) -> dict:
    model, ckpt = load_checkpoint_model(args.checkpoint_dir / name / "best.pt", device)
    classes = ckpt["classes"]

    val_ds = PlantDiseaseDataset(VALIDATION_MANIFEST, "validation", ckpt["class_to_idx"],
                                 get_eval_transforms())
    loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=device.type == "cuda",
                        persistent_workers=False)

    y_true, y_pred, val_loss, img_per_s = predict(model, loader, device)
    total_params, _ = count_parameters(model)

    metrics = {
        "model": name,
        "checkpoint": display_path(args.checkpoint_dir / name / "best.pt"),
        "best_epoch": ckpt["epoch"],
        "epochs_trained": len(ckpt["history"]),
        "split": "validation",
        "samples": int(len(y_true)),
        **classification_metrics(y_true, y_pred, len(classes)),
        "val_loss": val_loss,
        "parameters": total_params,
        "inference_images_per_s": round(img_per_s, 1),
        "device": str(device),
    }

    out = args.output_dir / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    label = MODEL_LABELS[name]
    report = save_classification_outputs(
        y_true, y_pred, classes, out,
        f"{label}: validation confusion matrix ({metrics['errors']} errors / "
        f"{metrics['samples']} images, accuracy {metrics['accuracy']:.2%})")
    plot_training_curves(ckpt["history"], ckpt["epoch"], f"{label}: training curves",
                         out / "training_curves.png")

    per_class_f1 = {cls: report[cls]["f1-score"] for cls in classes}
    worst = sorted(per_class_f1.items(), key=lambda kv: kv[1])[:5]
    return {"metrics": metrics, "history": ckpt["history"], "worst_classes": worst}


# --------------------------------------------------
# 5. COMPARISON
# --------------------------------------------------

def write_comparison(results: dict, output_dir: Path) -> str:
    ranked = sorted(results, key=lambda n: (results[n]["metrics"]["f1_macro"],
                                            results[n]["metrics"]["accuracy"]), reverse=True)
    best = ranked[0]

    rows = [("Validation accuracy", "accuracy", "{:.2%}"),
            ("Macro precision", "precision_macro", "{:.4f}"),
            ("Macro recall", "recall_macro", "{:.4f}"),
            ("Macro F1", "f1_macro", "{:.4f}"),
            ("Weighted F1", "f1_weighted", "{:.4f}"),
            ("Validation loss", "val_loss", "{:.4f}"),
            ("Misclassified images", "errors", "{}"),
            ("Best epoch / epochs trained", None, None),
            ("Parameters", "parameters", "{:,}"),
            ("Inference throughput (img/s)", "inference_images_per_s", "{}")]
    names = list(results)
    lines = ["# Model comparison (validation split, 6,540 images)", "",
             "| Metric | " + " | ".join(MODEL_LABELS[n] for n in names) + " |",
             "|---|" + "---:|" * len(names)]
    for title, key, fmt in rows:
        if key is None:
            cells = [f"{results[n]['metrics']['best_epoch']} / "
                     f"{results[n]['metrics']['epochs_trained']}" for n in names]
        else:
            cells = [fmt.format(results[n]["metrics"][key]) for n in names]
        lines.append(f"| {title} | " + " | ".join(cells) + " |")

    for n in names:
        lines += ["", f"**Lowest per-class F1, {MODEL_LABELS[n]}:** " + ", ".join(
            f"{cls} ({f1:.3f})" for cls, f1 in results[n]["worst_classes"])]

    m_best = results[best]["metrics"]
    lines += ["", "## Recommendation", "",
              f"**{MODEL_LABELS[best]}** has the higher validation macro F1 "
              f"({m_best['f1_macro']:.4f}) and accuracy ({m_best['accuracy']:.2%}). "
              "Macro F1 is the primary criterion because it weights all 38 classes "
              "equally despite class imbalance.", "",
              "Selection used the validation split only. The official test set has not "
              "been evaluated and should be used once, for the selected model."]
    text = "\n".join(lines) + "\n"
    (output_dir / "model_comparison.md").write_text(text, encoding="utf-8")
    (output_dir / "model_comparison.json").write_text(json.dumps(
        {"recommended": best, "criterion": "f1_macro (tie-break: accuracy)",
         "models": {n: results[n]["metrics"] for n in names}}, indent=2), encoding="utf-8")
    plot_validation_comparison(results, output_dir / "validation_accuracy_comparison.png")
    return best


# --------------------------------------------------
# 6. MAIN
# --------------------------------------------------

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Evaluate models on the validation split.")
    p.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    p.add_argument("--checkpoint-dir", type=Path, default=PROJECT_ROOT / "checkpoints")
    p.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports" / "evaluation")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    args = p.parse_args(argv)
    args.checkpoint_dir = args.checkpoint_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | split: validation only (official test set not used)")

    results = {}
    for name in args.models:
        try:
            results[name] = evaluate_model(name, args, device)
        except torch.cuda.OutOfMemoryError:
            print(f"CUDA out of memory evaluating {name}; retry with --batch-size "
                  f"{max(1, args.batch_size // 2)}")
            return 2
        m = results[name]["metrics"]
        print(f"\n{MODEL_LABELS[name]} (best epoch {m['best_epoch']} of {m['epochs_trained']})")
        print(f"  accuracy {m['accuracy']:.4f} | macro P {m['precision_macro']:.4f} "
              f"R {m['recall_macro']:.4f} F1 {m['f1_macro']:.4f} | weighted F1 "
              f"{m['f1_weighted']:.4f} | errors {m['errors']}/{m['samples']} | "
              f"{m['inference_images_per_s']} img/s")
        print(f"  reports -> {display_path(args.output_dir / name)}")

    if len(results) > 1:
        best = write_comparison(results, args.output_dir)
        print(f"\nRecommended model (validation macro F1): {MODEL_LABELS[best]}")
        print(f"Comparison -> {display_path(args.output_dir / 'model_comparison.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
