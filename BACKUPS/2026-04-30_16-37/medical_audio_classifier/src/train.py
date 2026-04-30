import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from config import (
    NUM_CLASSES, BATCH_SIZE, EPOCHS, LEARNING_RATE, WEIGHT_DECAY,
    GRADIENT_CLIP_NORM, EARLY_STOPPING_PATIENCE, SCHEDULER_PATIENCE,
    SCHEDULER_FACTOR, MIN_LR, SEED, UNIFIED_TRAIN_DATASETS, UNIFIED_VAL_DATASETS,
    set_seed
)
from model import build_model
from dataset import UnifiedRespiratoryDataset, collate_fn
from utils import (
    setup_logging, get_device, compute_class_weights, compute_metrics,
    save_checkpoint, load_checkpoint, get_gpu_memory_mb
)

# Live log file path (appended continuously)
LIVE_LOG_PATH = Path("E:/project 2/logs/audio_training_live.log")


def live_log(msg):
    """Log to live log file with real-time flush and console via logger."""
    # Write to live log file with flush
    try:
        with open(LIVE_LOG_PATH, "a", buffering=1, encoding="utf-8") as f:
            f.write(msg + "\n")
    except Exception as e:
        print(f"Failed to write live log: {e}")
    # Also print to console (optional)
    print(msg)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, logger, epoch, num_epochs, step_counter, last_checkpoint_time, best_val_f1, scheduler):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    local_step = 0

    for batch_idx, batch in enumerate(loader):
        batch_start = time.time()
        try:
            mels = batch["mel"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                outputs = model(mels)
                if torch.isnan(outputs).any():
                    live_log(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] | Epoch {epoch+1}/{num_epochs} | Step {batch_idx+1} | NaN output detected, skipping batch")
                    optimizer.zero_grad()
                    continue
                loss = criterion(outputs, labels)
                if torch.isnan(loss):
                    live_log(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] | Epoch {epoch+1}/{num_epochs} | Step {batch_idx+1} | NaN loss detected, skipping batch")
                    optimizer.zero_grad()
                    continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
            if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                live_log(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] | Epoch {epoch+1}/{num_epochs} | Step {batch_idx+1} | NaN gradient detected, skipping batch")
                optimizer.zero_grad()
                scaler.update()
                continue
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            local_step += 1
            step_counter[0] += 1

            # Batch-level live logging (strict format)
            batch_time = time.time() - batch_start
            current_lr = optimizer.param_groups[0]["lr"]
            gpu_mem = get_gpu_memory_mb()
            batch_acc = 100.0 * correct / max(total, 1)
            avg_loss = running_loss / max(local_step, 1)

            live_log(
                f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] | "
                f"Epoch {epoch+1}/{num_epochs} | Step {batch_idx+1} | "
                f"Loss: {loss.item():.4f} | Accuracy: {batch_acc:.1f}% | "
                f"LR: {current_lr:.5f} | GPU Memory: {gpu_mem:.0f} MB | "
                f"Batch Time: {batch_time:.2f} sec"
            )

            # Time-based checkpoint every 5 minutes (300 seconds)
            current_time = time.time()
            if current_time - last_checkpoint_time[0] >= 300:
                live_log(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] | Auto-checkpoint: Saving after 5 minutes")
                save_checkpoint(model, optimizer, scheduler, epoch + 1, best_val_f1, False, logger)
                last_checkpoint_time[0] = current_time

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                live_log(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] | Epoch {epoch+1}/{num_epochs} | Step {batch_idx+1} | CUDA OOM, clearing cache")
                torch.cuda.empty_cache()
                optimizer.zero_grad()
            else:
                live_log(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] | Epoch {epoch+1}/{num_epochs} | Step {batch_idx+1} | Error: {e}")
                optimizer.zero_grad()

    return running_loss / max(len(loader), 1), 100.0 * correct / max(total, 1)


def validate(model, loader, criterion, device, logger):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            try:
                mels = batch["mel"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)
                outputs = model(mels)
                if torch.isnan(outputs).any():
                    continue
                loss = criterion(outputs, labels)
                if torch.isnan(loss):
                    continue
                running_loss += loss.item()
                probs = torch.softmax(outputs, dim=1)[:, 1]
                _, predicted = outputs.max(1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
            except Exception as e:
                logger.error(f"[Val] Error: {e}")
                continue
    if len(all_labels) == 0:
        return float("inf"), 0.0, {}
    avg_loss = running_loss / len(all_labels)
    metrics = compute_metrics(all_labels, all_preds, all_probs)
    return avg_loss, metrics["f1"], metrics


def main():
    logger = setup_logging()
    live_log("=" * 60)
    live_log("MEDICAL AUDIO CLASSIFIER TRAINING (FROM SCRATCH)")
    live_log("=" * 60)

    # Ensure live log file directory exists
    LIVE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LIVE_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"\n=== Training session started at {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")

    set_seed(SEED)
    device, gpu_name, gpu_mem = get_device()
    live_log(f"Device: {device} | GPU: {gpu_name} | VRAM: {gpu_mem:.1f} GB")

    live_log("Loading unified training dataset...")
    train_dataset = UnifiedRespiratoryDataset(UNIFIED_TRAIN_DATASETS, augment=True)
    live_log("Loading unified validation dataset...")
    val_dataset = UnifiedRespiratoryDataset(UNIFIED_VAL_DATASETS, augment=False)
    live_log(f"Train: {len(train_dataset)} | Val: {len(val_dataset)}")

    batch_size = BATCH_SIZE
    while batch_size >= 8:
        try:
            train_loader = DataLoader(
                train_dataset, batch_size=batch_size, shuffle=True,
                num_workers=0, pin_memory=(device.type == "cuda"),
                collate_fn=collate_fn, drop_last=True
            )
            val_loader = DataLoader(
                val_dataset, batch_size=batch_size, shuffle=False,
                num_workers=0, pin_memory=(device.type == "cuda"),
                collate_fn=collate_fn
            )
            break
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                batch_size //= 2
                live_log(f"Reduced batch size to {batch_size}")
                torch.cuda.empty_cache()
            else:
                raise
    live_log(f"Batch size: {batch_size}")

    model = build_model(num_classes=NUM_CLASSES, dropout=0.5, device=device)
    live_log(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    class_weights = compute_class_weights(train_dataset)
    live_log(f"Class weights: {class_weights.tolist()}")
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=SCHEDULER_FACTOR, patience=SCHEDULER_PATIENCE, min_lr=MIN_LR
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    start_epoch, best_val_f1 = load_checkpoint(model, optimizer, scheduler, device, logger)
    epochs_no_improve = 0
    last_checkpoint_time = [time.time()]  # mutable list so we can update inside train_one_epoch
    step_counter = [0]  # mutable list for total steps

    for epoch in range(start_epoch, EPOCHS):
        epoch_start = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, logger,
            epoch, EPOCHS, step_counter, last_checkpoint_time, best_val_f1, scheduler
        )
        val_loss, val_f1, val_metrics = validate(model, val_loader, criterion, device, logger)
        epoch_time = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]["lr"]

        live_log(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] | "
            f"Epoch {epoch+1}/{EPOCHS} COMPLETED | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.1f}% | "
            f"Val Loss: {val_loss:.4f} | Val F1: {val_f1*100:.2f}% | "
            f"Val Acc: {val_metrics.get('accuracy', 0)*100:.1f}% | Val ROC-AUC: {val_metrics.get('roc_auc', 0):.3f} | "
            f"LR: {current_lr:.2e} | Time: {epoch_time:.1f}s | GPU: {get_gpu_memory_mb():.0f}MB"
        )

        import json
        metrics_path = Path("logs/epoch_metrics.json")
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metrics_path, "a") as f:
            json.dump({
                "epoch": epoch+1,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_f1": val_f1,
                "val_metrics": val_metrics,
                "lr": current_lr
            }, f)
            f.write("\n")

        scheduler.step(val_loss)
        is_best = val_f1 > best_val_f1
        if is_best:
            best_val_f1 = val_f1
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        save_checkpoint(model, optimizer, scheduler, epoch+1, best_val_f1, is_best, logger)

        if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
            live_log(f"Early stopping at epoch {epoch+1}")
            break
        if device.type == "cuda":
            torch.cuda.empty_cache()

    live_log("=" * 60)
    live_log(f"Training complete. Best Val F1: {best_val_f1*100:.2f}%")
    live_log("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        logger = setup_logging()
        logger.error(f"Fatal error: {e}")
        logger.error(traceback.format_exc())
        raise
