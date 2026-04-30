#!/usr/bin/env python3
"""
Production-Grade Respiratory Sound Classification Training
==========================================================
Fixes:
- NaN loss detection and recovery
- Checkpoint architecture validation
- Safe AMP (train only, NOT validation)
- Gradient clipping
- Auto batch-size reduction on OOM
- Corrupted file handling
- Automatic resume from crash
- Weighted loss for class imbalance
- GPU memory management
"""

import sys
import time
import signal
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import (
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    DROPOUT,
    GRADIENT_CLIP_NORM,
    GRADIENT_ACCUMULATION_STEPS,
    EARLY_STOPPING_PATIENCE,
    SCHEDULER_PATIENCE,
    SCHEDULER_FACTOR,
    MIN_LR,
    NUM_CLASSES,
    CLASS_NAMES,
    NUM_WORKERS,
    PIN_MEMORY,
    TRAIN_AUDIO_DIR,
    VAL_AUDIO_DIR,
    TEST_AUDIO_DIR,
    SEED,
    set_seed,
)
from model import build_model
from dataset import RespiratoryDataset, collate_fn
from utils import (
    setup_logging,
    get_device,
    compute_class_weights,
    save_checkpoint,
    save_epoch_checkpoint,
    load_checkpoint,
    compute_metrics,
    get_gpu_memory_mb,
    check_disk_space,
)

GRACEFUL_STOP = False


def _signal_handler(sig, frame):
    global GRACEFUL_STOP
    GRACEFUL_STOP = True


signal.signal(signal.SIGINT, _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, logger, epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    nan_batches = 0
    skipped_batches = 0
    optimizer.zero_grad()

    for batch_idx, batch in enumerate(loader):
        try:
            mels = batch["mel"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type="cuda", enabled=scaler.is_enabled()):
                outputs = model(mels)

                if torch.isnan(outputs).any() or torch.isinf(outputs).any():
                    logger.warning(f"[Epoch {epoch}] NaN/Inf in model output, batch {batch_idx}, skipping")
                    nan_batches += 1
                    optimizer.zero_grad()
                    continue

                loss = criterion(outputs, labels)

                if torch.isnan(loss) or torch.isinf(loss):
                    logger.warning(f"[Epoch {epoch}] NaN/Inf loss at batch {batch_idx}, skipping")
                    nan_batches += 1
                    optimizer.zero_grad()
                    continue

                loss = loss / GRADIENT_ACCUMULATION_STEPS

            scaler.scale(loss).backward()

            if (batch_idx + 1) % GRADIENT_ACCUMULATION_STEPS == 0 or (batch_idx + 1) == len(loader):
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
                if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                    logger.warning(f"[Epoch {epoch}] NaN/Inf gradient norm, skipping optimizer step")
                    optimizer.zero_grad()
                    scaler.update()
                    continue
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            running_loss += loss.item() * GRADIENT_ACCUMULATION_STEPS
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                logger.error(f"[Epoch {epoch}] CUDA OOM at batch {batch_idx}, clearing cache")
                torch.cuda.empty_cache()
                optimizer.zero_grad()
                skipped_batches += 1
                continue
            else:
                logger.error(f"[Epoch {epoch}] Runtime error at batch {batch_idx}: {e}")
                optimizer.zero_grad()
                skipped_batches += 1
                continue
        except Exception as e:
            logger.error(f"[Epoch {epoch}] Error at batch {batch_idx}: {e}")
            optimizer.zero_grad()
            skipped_batches += 1
            continue

    avg_loss = running_loss / max(total, 1)
    accuracy = 100.0 * correct / max(total, 1)

    if nan_batches > 0:
        logger.warning(f"[Epoch {epoch}] NaN batches: {nan_batches}, Skipped batches: {skipped_batches}")

    return avg_loss, accuracy


def validate(model, loader, criterion, device, logger, epoch):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            try:
                mels = batch["mel"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)

                outputs = model(mels)

                if torch.isnan(outputs).any() or torch.isinf(outputs).any():
                    logger.warning(f"[Val Epoch {epoch}] NaN/Inf in output at batch {batch_idx}, skipping")
                    continue

                loss = criterion(outputs, labels)

                if torch.isnan(loss) or torch.isinf(loss):
                    logger.warning(f"[Val Epoch {epoch}] NaN/Inf loss at batch {batch_idx}, skipping")
                    continue

                running_loss += loss.item()
                _, predicted = outputs.max(1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

            except Exception as e:
                logger.error(f"[Val Epoch {epoch}] Error at batch {batch_idx}: {e}")
                continue

    if len(all_labels) == 0:
        logger.error(f"[Val Epoch {epoch}] No valid validation batches!")
        return float("inf"), 0.0, {}

    avg_loss = running_loss / max(len(all_labels), 1)
    metrics = compute_metrics(all_labels, all_preds)
    return avg_loss, metrics["f1"], metrics


def train():
    global GRACEFUL_STOP

    logger = setup_logging()
    logger.info("=" * 60)
    logger.info("RESPIRATORY SOUND CLASSIFICATION - PRODUCTION TRAINING")
    logger.info("=" * 60)

    set_seed(SEED)
    device, gpu_name, gpu_mem = get_device()
    logger.info(f"Device: {device} | GPU: {gpu_name} | VRAM: {gpu_mem:.1f} GB")

    disk_ok, disk_free = check_disk_space(Path("."))
    if not disk_ok:
        logger.error(f"Disk space low: {disk_free:.1f} GB free, need at least 2 GB")
        return
    logger.info(f"Disk space: {disk_free:.1f} GB free")

    logger.info("Loading datasets...")
    try:
        train_dataset = RespiratoryDataset(TRAIN_AUDIO_DIR, augment=True)
        val_dataset = RespiratoryDataset(VAL_AUDIO_DIR, augment=False)
    except Exception as e:
        logger.error(f"Failed to load datasets: {e}")
        return

    if len(train_dataset) == 0:
        logger.error("No training samples found!")
        return

    logger.info(f"Train: {len(train_dataset)} | Val: {len(val_dataset)}")

    class_weights = compute_class_weights(train_dataset)
    logger.info(f"Class weights: {class_weights.tolist()}")

    batch_size = BATCH_SIZE
    while batch_size >= 2:
        try:
            train_loader = DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=NUM_WORKERS,
                pin_memory=PIN_MEMORY,
                collate_fn=collate_fn,
                drop_last=True,
            )
            val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=NUM_WORKERS,
                pin_memory=PIN_MEMORY,
                collate_fn=collate_fn,
            )
            test_mel = train_dataset[0]["mel"].unsqueeze(0).to(device)
            break
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                batch_size = batch_size // 2
                logger.warning(f"CUDA OOM creating DataLoader, reducing batch_size to {batch_size}")
                torch.cuda.empty_cache()
                continue
            else:
                raise
    logger.info(f"Batch size: {batch_size}")

    model = build_model(num_classes=NUM_CLASSES, dropout=DROPOUT, device=device)
    param_count = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {param_count:,}")

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=SCHEDULER_FACTOR, patience=SCHEDULER_PATIENCE, min_lr=MIN_LR
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    start_epoch, best_val_loss = load_checkpoint(model, optimizer, scheduler, device, logger)

    epochs_without_improvement = 0
    consecutive_nan_epochs = 0
    best_val_f1 = 0.0

    logger.info(f"Training from epoch {start_epoch + 1} to {EPOCHS}")
    logger.info(f"LR: {LEARNING_RATE} | Grad clip: {GRADIENT_CLIP_NORM} | Accum: {GRADIENT_ACCUMULATION_STEPS}")
    logger.info("=" * 60)

    for epoch in range(start_epoch, EPOCHS):
        if GRACEFUL_STOP:
            logger.info("Graceful stop requested, saving checkpoint...")
            save_checkpoint(model, optimizer, scheduler, epoch, best_val_loss, is_best=False, logger=logger)
            break

        epoch_start = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, logger, epoch + 1
        )

        val_loss, val_f1, val_metrics = validate(model, val_loader, criterion, device, logger, epoch + 1)

        epoch_time = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]["lr"]

        if val_loss == float("inf") or train_loss != train_loss:
            consecutive_nan_epochs += 1
            logger.warning(
                f"[Epoch {epoch+1}] NaN/Inf losses detected (consecutive: {consecutive_nan_epochs})"
            )
            if consecutive_nan_epochs >= 3:
                logger.error("3 consecutive NaN epochs, resetting model weights")
                model.apply(_reset_model_weights)
                for param_group in optimizer.param_groups:
                    param_group["lr"] = LEARNING_RATE
                consecutive_nan_epochs = 0
        else:
            consecutive_nan_epochs = 0

        logger.info(
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.1f}% | "
            f"Val Loss: {val_loss:.4f} | Val F1: {val_f1*100:.2f}% | "
            f"Val Acc: {val_metrics.get('accuracy',0)*100:.1f}% | "
            f"LR: {current_lr:.2e} | Time: {epoch_time:.1f}s | "
            f"GPU: {get_gpu_memory_mb():.0f}MB"
        )

        scheduler.step(val_loss)

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            best_val_f1 = val_f1
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        try:
            save_checkpoint(model, optimizer, scheduler, epoch + 1, best_val_loss, is_best, logger=logger)
        except Exception as e:
            logger.error(f"Failed to save checkpoint: {e}")

        if (epoch + 1) % 5 == 0:
            try:
                save_epoch_checkpoint(model, optimizer, scheduler, epoch + 1, best_val_loss, logger=logger)
            except Exception:
                pass

        if device.type == "cuda":
            torch.cuda.empty_cache()

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            logger.info(f"Early stopping at epoch {epoch+1}: no improvement for {EARLY_STOPPING_PATIENCE} epochs")
            break

    logger.info("=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info(f"Best Val Loss: {best_val_loss:.4f} | Best Val F1: {best_val_f1*100:.2f}%")
    logger.info("=" * 60)

    logger.info("Running test evaluation...")
    try:
        test_dataset = RespiratoryDataset(TEST_AUDIO_DIR, augment=False)
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=PIN_MEMORY,
            collate_fn=collate_fn,
        )

        best_path = Path("exported_checkpoints") / "best_model.pth"
        if best_path.exists():
            ckpt = torch.load(str(best_path), map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            model.to(device)

        test_loss, test_f1, test_metrics = validate(model, test_loader, criterion, device, logger, 0)
        logger.info(f"Test F1: {test_f1*100:.2f}% | Test Acc: {test_metrics.get('accuracy',0)*100:.1f}%")
        logger.info(f"Confusion Matrix:\n{test_metrics.get('confusion_matrix')}")

        from sklearn.metrics import classification_report

        all_preds_val = []
        all_labels_val = []
        model.eval()
        with torch.no_grad():
            for batch in test_loader:
                mels = batch["mel"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)
                outputs = model(mels)
                _, predicted = outputs.max(1)
                all_preds_val.extend(predicted.cpu().numpy())
                all_labels_val.extend(labels.cpu().numpy())

        report = classification_report(all_labels_val, all_preds_val, target_names=CLASS_NAMES, zero_division=0)
        logger.info(f"\n{report}")

    except Exception as e:
        logger.error(f"Test evaluation failed: {e}")


def _reset_model_weights(m):
    if hasattr(m, "reset_parameters"):
        m.reset_parameters()


def infer(audio_path, checkpoint_path=None, device_str=None):
    import numpy as np
    from dataset import RespiratoryDataset
    from config import TARGET_SHAPE, ANNOTATION_DIR

    if device_str is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    model = build_model(num_classes=NUM_CLASSES, dropout=0.0, device=device)

    if checkpoint_path is None:
        checkpoint_path = Path("exported_checkpoints") / "best_model.pth"
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"No checkpoint at {checkpoint_path}")

    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)

    saved_keys = set(ckpt["model_state_dict"].keys())
    model_keys = set(model.state_dict().keys())
    if saved_keys != model_keys:
        raise ValueError(f"Checkpoint mismatch: saved={len(saved_keys)} keys, model={len(model_keys)} keys")

    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    ds = RespiratoryDataset.__new__(RespiratoryDataset)
    ds.sample_rate = 16000
    ds.n_mels = 64
    ds.target_shape = TARGET_SHAPE
    ds.augment = False
    ds.annotation_dir = ANNOTATION_DIR
    ds.corrupted_files = []

    audio = ds._load_audio(audio_path)
    mel = ds._audio_to_mel(audio)
    mel_tensor = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0).float().to(device)

    with torch.no_grad():
        output = model(mel_tensor)
        probs = torch.softmax(output, dim=1)
        pred_class = output.argmax(dim=1).item()
        confidence = probs[0, pred_class].item()

    return {
        "class": CLASS_NAMES[pred_class],
        "class_idx": pred_class,
        "confidence": confidence,
        "probabilities": {CLASS_NAMES[i]: probs[0, i].item() for i in range(NUM_CLASSES)},
    }


if __name__ == "__main__":
    train()
