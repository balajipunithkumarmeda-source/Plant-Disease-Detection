"""
Train the custom CNN baseline or EfficientNet-B0 on the PlantVillage
training split, using the validation split for early stopping and model
selection. The official test set is never touched by this script.

Examples (run from the project root):

    # Custom CNN baseline
    venv\\Scripts\\python.exe src\\train.py --model custom_cnn --epochs 15

    # EfficientNet-B0: frozen backbone, then optional fine-tuning
    venv\\Scripts\\python.exe src\\train.py --model efficientnet_b0 --epochs 3 --fine-tune-epochs 3

    # Resume an interrupted run from its last checkpoint
    venv\\Scripts\\python.exe src\\train.py --model custom_cnn --epochs 15 --resume

    # Quick smoke test (a few batches per epoch, separate output folder)
    venv\\Scripts\\python.exe src\\train.py --model custom_cnn --epochs 2 \\
        --max-train-batches 30 --max-val-batches 10 --output-dir checkpoints/smoke_custom_cnn

Outputs in --output-dir (default checkpoints/<model>/):
    best.pt        best weights by validation accuracy (+ metadata)
    last.pt        full training state for --resume (optimizer, scheduler,
                   AMP scaler, history, early-stopping counters, RNG state)
    history.json   per-epoch metrics
    config.json    run configuration
    train.log      log file
"""

from dataclasses import dataclass
from pathlib import Path
import argparse
import json
import logging
import os
import random
import sys
import time

import numpy as np
import torch
from torch import nn

from dataloader import create_dataloaders
from dataset import PROJECT_ROOT
from models import (
    MODEL_NAMES,
    backbone_is_frozen,
    build_model,
    count_parameters,
    set_backbone_trainable,
)

LOG = logging.getLogger("train")

DEFAULTS = {
    #                  epochs  batch  lr
    "custom_cnn":      (15,    32,    1e-3),
    "efficientnet_b0": (3,     16,    1e-3),
}


@dataclass
class Stage:
    """One phase of training with its own optimizer and early stopping."""
    name: str
    epochs: int
    lr: float
    backbone_trainable: bool | None   # None = model has no frozen/unfrozen split


# --------------------------------------------------
# 1. SETUP HELPERS
# --------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a PlantVillage classifier.")
    p.add_argument("--model", required=True, choices=MODEL_NAMES)
    p.add_argument("--epochs", type=int, help="epochs for the main stage "
                   "(frozen-backbone stage for EfficientNet)")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float, help="learning rate for the main stage")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--fine-tune-epochs", type=int, default=0,
                   help="EfficientNet only: epochs with the whole network unfrozen (0 = skip)")
    p.add_argument("--fine-tune-lr", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=4,
                   help="early stopping: epochs without validation-accuracy improvement")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--resume", action="store_true", help="continue from last.pt")
    p.add_argument("--overwrite", action="store_true",
                   help="allow starting fresh in a folder that already has checkpoints")
    p.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    p.add_argument("--max-train-batches", type=int, help="smoke tests: limit batches per epoch")
    p.add_argument("--max-val-batches", type=int, help="smoke tests: limit validation batches")
    p.add_argument("--log-every", type=int, default=100, help="log every N training batches")
    args = p.parse_args(argv)

    default_epochs, default_batch, default_lr = DEFAULTS[args.model]
    args.epochs = args.epochs or default_epochs
    args.batch_size = args.batch_size or default_batch
    args.lr = args.lr or default_lr
    if args.output_dir is None:
        args.output_dir = PROJECT_ROOT / "checkpoints" / args.model
    elif not args.output_dir.is_absolute():
        args.output_dir = PROJECT_ROOT / args.output_dir
    if args.fine_tune_epochs and args.model != "efficientnet_b0":
        p.error("--fine-tune-epochs only applies to efficientnet_b0")
    if min(args.epochs, args.batch_size, args.patience) < 1 or args.fine_tune_epochs < 0:
        p.error("epochs, batch size and patience must be >= 1")
    return args


def setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    LOG.setLevel(logging.INFO)
    LOG.handlers.clear()
    for handler in (logging.StreamHandler(sys.stdout),
                    logging.FileHandler(output_dir / "train.log", encoding="utf-8")):
        handler.setFormatter(formatter)
        LOG.addHandler(handler)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # benchmark=False avoids run-to-run algorithm selection differences.
    # Some CUDA kernels remain non-deterministic, so GPU results can differ
    # very slightly between runs.
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_stages(args) -> list[Stage]:
    if args.model == "custom_cnn":
        return [Stage("train", args.epochs, args.lr, None)]
    stages = [Stage("frozen_backbone", args.epochs, args.lr, False)]
    if args.fine_tune_epochs:
        stages.append(Stage("fine_tune", args.fine_tune_epochs, args.fine_tune_lr, True))
    return stages


def save_atomic(obj, path: Path) -> None:
    """Write to a temp file first so a crash never leaves a corrupt checkpoint."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_json(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


# --------------------------------------------------
# 2. TRAIN / VALIDATE ONE EPOCH
# --------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer, scaler, device, use_amp,
                    epoch_label: str, max_batches=None, log_every=100) -> tuple[float, float]:
    model.train()
    if backbone_is_frozen(model):
        # Frozen pretrained backbone: keep BatchNorm running statistics fixed.
        model.features.eval()

    total = len(loader) if max_batches is None else min(max_batches, len(loader))
    loss_sum, correct, seen = 0.0, 0, 0
    start = time.perf_counter()

    for step, (images, labels) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"{epoch_label}: non-finite training loss ({loss.item()}) at batch {step}. "
                "Try a lower learning rate or --no-amp."
            )

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch = labels.size(0)
        loss_sum += loss.item() * batch
        correct += (logits.argmax(1) == labels).sum().item()
        seen += batch

        if step % log_every == 0 or step == total:
            elapsed = time.perf_counter() - start
            LOG.info(f"{epoch_label} | batch {step}/{total} | loss {loss_sum / seen:.4f} | "
                     f"acc {correct / seen:.4f} | {seen / elapsed:.0f} img/s")
        if step == total:
            break

    return loss_sum / seen, correct / seen


@torch.no_grad()
def validate(model, loader, criterion, device, use_amp, max_batches=None) -> tuple[float, float]:
    model.eval()
    loss_sum, correct, seen = 0.0, 0, 0
    for step, (images, labels) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite validation loss at batch {step}")
        loss_sum += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        seen += labels.size(0)
        if max_batches is not None and step >= max_batches:
            break
    return loss_sum / seen, correct / seen


# --------------------------------------------------
# 3. TRAINING DRIVER
# --------------------------------------------------

def run(args) -> int:
    out = args.output_dir
    last_path, best_path = out / "last.pt", out / "best.pt"

    if not args.resume and last_path.exists() and not args.overwrite:
        LOG.error(f"{last_path} already exists. Use --resume to continue it, "
                  "--overwrite to start fresh, or a different --output-dir.")
        return 1
    if args.resume and not last_path.exists():
        LOG.error(f"--resume given but no checkpoint found at {last_path}")
        return 1

    set_seed(args.seed)
    device = get_device()
    use_amp = device.type == "cuda" and not args.no_amp
    LOG.info(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
             + f" | mixed precision: {use_amp}")

    loaders = create_dataloaders(batch_size=args.batch_size, num_workers=args.num_workers,
                                 seed=args.seed)
    num_classes = len(loaders.classes)
    LOG.info(f"Train samples: {len(loaders.train.dataset)} | validation samples: "
             f"{len(loaders.validation.dataset)} | classes: {num_classes} | "
             f"batch size: {args.batch_size} | workers: {args.num_workers}")
    # loaders.test is deliberately never used during training/model selection.

    model = build_model(args.model, num_classes=num_classes, pretrained=not args.resume).to(device)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    stages = build_stages(args)

    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config["stages"] = [s.__dict__ for s in stages]
    config["device"] = str(device)

    # ---------- Fresh start or resume ----------
    history, best = [], {"val_acc": -1.0, "val_loss": float("inf"), "epoch": None}
    start_stage, start_stage_epoch, bad_epochs, stage_done = 0, 0, 0, False
    ckpt = None

    if args.resume:
        ckpt = torch.load(last_path, map_location=device, weights_only=True)
        if ckpt["model_name"] != args.model:
            LOG.error(f"Checkpoint is for {ckpt['model_name']}, not {args.model}")
            return 1
        model.load_state_dict(ckpt["model_state"])
        history, best = ckpt["history"], ckpt["best"]
        start_stage, start_stage_epoch = ckpt["stage_idx"], ckpt["stage_epoch"]
        bad_epochs = ckpt["bad_epochs"]
        # A stage is finished if it early-stopped or reached the (possibly
        # increased) number of epochs requested on this command line.
        stage_done = ckpt["early_stopped"] or (
            start_stage < len(stages) and start_stage_epoch >= stages[start_stage].epochs)
        torch.set_rng_state(ckpt["torch_rng_state"].cpu())
        if stage_done:
            start_stage, start_stage_epoch, bad_epochs = start_stage + 1, 0, 0
        LOG.info(f"Resumed from {last_path.name}: {len(history)} epochs done, "
                 f"best val acc {best['val_acc']:.4f} (epoch {best['epoch']})")

    if start_stage >= len(stages):
        # Leave config.json untouched: it must keep describing the run that
        # actually produced the checkpoints.
        LOG.info("All configured stages already completed; nothing to do.")
        return 0

    write_json(config, out / "config.json")

    # ---------- Stage loop ----------
    for stage_idx in range(start_stage, len(stages)):
        stage = stages[stage_idx]
        resuming_mid_stage = ckpt is not None and stage_idx == ckpt["stage_idx"] and not stage_done

        if stage.backbone_trainable is not None:
            if stage_idx > 0 and not resuming_mid_stage and best_path.exists():
                # Fine-tuning starts from the best frozen-stage weights.
                best_ckpt = torch.load(best_path, map_location=device, weights_only=True)
                model.load_state_dict(best_ckpt["model_state"])
                LOG.info(f"Loaded best weights (epoch {best_ckpt['epoch']}) before '{stage.name}'")
            set_backbone_trainable(model, stage.backbone_trainable)

        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=stage.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=1)
        if resuming_mid_stage:
            optimizer.load_state_dict(ckpt["optimizer_state"])
            scheduler.load_state_dict(ckpt["scheduler_state"])
            scaler.load_state_dict(ckpt["scaler_state"])
        else:
            start_stage_epoch, bad_epochs = 0, 0

        total_params, trainable_params = count_parameters(model)
        LOG.info(f"=== Stage '{stage.name}' | epochs {stage.epochs} | lr {stage.lr:g} | "
                 f"params {total_params:,} (trainable {trainable_params:,}) ===")

        for stage_epoch in range(start_stage_epoch, stage.epochs):
            global_epoch = len(history) + 1
            label = f"[{stage.name}] epoch {stage_epoch + 1}/{stage.epochs}"
            # Re-seed the shuffle per epoch so the order is reproducible after resume.
            loaders.train.generator.manual_seed(args.seed + global_epoch)

            epoch_start = time.perf_counter()
            train_loss, train_acc = train_one_epoch(
                model, loaders.train, criterion, optimizer, scaler, device, use_amp,
                label, args.max_train_batches, args.log_every)
            val_loss, val_acc = validate(model, loaders.validation, criterion, device,
                                         use_amp, args.max_val_batches)
            epoch_time = time.perf_counter() - epoch_start
            lr_now = optimizer.param_groups[0]["lr"]
            scheduler.step(val_loss)

            improved = val_acc > best["val_acc"] or (
                val_acc == best["val_acc"] and val_loss < best["val_loss"])
            if improved:
                best = {"val_acc": val_acc, "val_loss": val_loss, "epoch": global_epoch}
                bad_epochs = 0
            else:
                bad_epochs += 1

            history.append({
                "epoch": global_epoch, "stage": stage.name, "lr": lr_now,
                "train_loss": train_loss, "train_acc": train_acc,
                "val_loss": val_loss, "val_acc": val_acc,
                "epoch_time_s": round(epoch_time, 1),
            })
            LOG.info(f"{label} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
                     f"val loss {val_loss:.4f} acc {val_acc:.4f} | lr {lr_now:g} | "
                     f"{epoch_time / 60:.1f} min" + (" | NEW BEST" if improved else
                                                    f" | no improvement ({bad_epochs}/{args.patience})"))

            stop_early = bad_epochs >= args.patience
            common = {
                "model_name": args.model, "num_classes": num_classes,
                "class_to_idx": loaders.class_to_idx, "classes": loaders.classes,
                "config": config, "history": history, "best": best,
                "epoch": global_epoch, "torch_version": str(torch.__version__),
            }
            if improved:
                save_atomic({**common, "model_state": model.state_dict(),
                             "val_acc": val_acc, "val_loss": val_loss}, best_path)
            save_atomic({**common,
                         "model_state": model.state_dict(),
                         "optimizer_state": optimizer.state_dict(),
                         "scheduler_state": scheduler.state_dict(),
                         "scaler_state": scaler.state_dict(),
                         "stage_idx": stage_idx, "stage_epoch": stage_epoch + 1,
                         "early_stopped": stop_early, "bad_epochs": bad_epochs,
                         "torch_rng_state": torch.get_rng_state()}, last_path)
            write_json(history, out / "history.json")

            if stop_early:
                LOG.info(f"Early stopping '{stage.name}': no validation-accuracy "
                         f"improvement for {args.patience} epochs")
                break

        stage_done = False

    LOG.info(f"Training finished. Best val acc {best['val_acc']:.4f} at epoch {best['epoch']} "
             f"-> {best_path}")
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    setup_logging(args.output_dir)
    try:
        return run(args)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        LOG.error(
            f"CUDA out of memory at batch size {args.batch_size}. The last completed epoch "
            f"is saved in {args.output_dir / 'last.pt'} (if any). Re-run with a smaller batch, "
            f"e.g. --batch-size {max(1, args.batch_size // 2)} (add --resume to continue), "
            "keep mixed precision enabled, and close other GPU applications."
        )
        return 2
    except KeyboardInterrupt:
        LOG.warning("Interrupted. Resume later with --resume.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
