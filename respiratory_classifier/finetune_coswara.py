import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from config import (
    COSWARA_FINETUNE_LR,
    COSWARA_BATCH_SIZE,
    COSWARA_EPOCHS,
    COSWARA_EARLY_STOP_PATIENCE,
    COSWARA_CHECKPOINT_DIR,
    COSWARA_PHASE1_EPOCHS,
    NUM_CLASSES,
    CLASS_NAMES,
    SEED,
    GRADIENT_CLIP_NORM,
    set_seed,
)
from model import build_model
from dataset import CoswaraDataset, collate_fn
from utils import (
    setup_logging,
    get_device,
    compute_class_weights,
    save_checkpoint,
    load_checkpoint,
    compute_metrics,
    get_gpu_memory_mb,
    check_disk_space,
)

COSWARA_CKPT_PATH = Path("exported_checkpoints") / "best_model.pth"


def freeze_backbone(model):
    for param in model.stem.parameters():
        param.requires_grad = False
    for param in model.layer1.parameters():
        param.requires_grad = False
    for param in model.layer2.parameters():
        param.requires_grad = False
    for param in model.layer3.parameters():
        param.requires_grad = False
    # Keep classifier head trainable
    for param in model.classifier.parameters():
        param.requires_grad = True


def unfreeze_all(model):
    for param in model.parameters():
        param.requires_grad = True


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, logger, epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    nan_batches = 0

    for batch_idx, batch in enumerate(loader):
        try:
            mels = batch["mel"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                outputs = model(mels)
                if torch.isnan(outputs).any() or torch.isinf(outputs).any():
                    logger.warning(f"[Epoch {epoch}] NaN/Inf in output, batch {batch_idx}")
                    nan_batches += 1
                    optimizer.zero_grad()
                    continue
                loss = criterion(outputs, labels)
                if torch.isnan(loss) or torch.isinf(loss):
                    logger.warning(f"[Epoch {epoch}] NaN/Inf loss, batch {batch_idx}")
                    nan_batches += 1
                    optimizer.zero_grad()
                    continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
            if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                logger.warning(f"[Epoch {epoch}] NaN gradient, batch {batch_idx}")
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

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                logger.error(f"[Epoch {epoch}] CUDA OOM, batch {batch_idx}")
                torch.cuda.empty_cache()
                optimizer.zero_grad()
                continue
            else:
                logger.error(f"[Epoch {epoch}] Error: {e}")
                optimizer.zero_grad()
                continue

    avg_loss = running_loss / max(len(loader), 1)
    acc = 100.0 * correct / max(total, 1)
    if nan_batches > 0:
        logger.warning(f"[Epoch {epoch}] {nan_batches} NaN batches")
    return avg_loss, acc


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
                if torch.isnan(outputs).any():
                    continue
                loss = criterion(outputs, labels)
                if torch.isnan(loss):
                    continue
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
            except Exception as e:
                logger.error(f"[Val Epoch {epoch}] Error: {e}")
                continue

    if len(all_labels) == 0:
        return float("inf"), 0.0, {}
    avg_loss = running_loss / len(all_labels)
    metrics = compute_metrics(all_labels, all_preds)
    return avg_loss, metrics["f1"], metrics


def finetune():
    logger = setup_logging(Path("training_log_coswara.txt"))
    logger.info("=" * 60)
    logger.info("COSWARA FINE-TUNING STARTED")
    logger.info("=" * 60)

    set_seed(SEED)
    device, gpu_name, gpu_mem = get_device()
    logger.info(f"Device: {device} | GPU: {gpu_name} | VRAM: {gpu_mem:.1f} GB")

    # Load datasets
    logger.info("Loading Coswara datasets...")
    try:
        train_dataset = CoswaraDataset(split="train", augment=True)
        val_dataset = CoswaraDataset(split="val", augment=False)
    except Exception as e:
        logger.error(f"Failed to load Coswara datasets: {e}")
        return

    if len(train_dataset) == 0 or len(val_dataset) == 0:
        logger.error("No Coswara samples found!")
        return
    logger.info(f"Train: {len(train_dataset)} | Val: {len(val_dataset)}")

    # Compute class weights
    class_weights = compute_class_weights(train_dataset)
    logger.info(f"Class weights: {class_weights.tolist()}")

    # DataLoaders
    batch_size = COSWARA_BATCH_SIZE
    while batch_size >= 8:
        try:
            train_loader = DataLoader(
                train_dataset, batch_size=batch_size, shuffle=True, num_workers=0,
                pin_memory=(device.type == "cuda"), collate_fn=collate_fn, drop_last=True
            )
            val_loader = DataLoader(
                val_dataset, batch_size=batch_size, shuffle=False, num_workers=0,
                pin_memory=(device.type == "cuda"), collate_fn=collate_fn
            )
            break
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                batch_size = batch_size // 2
                logger.warning(f"Reduced batch size to {batch_size}")
                torch.cuda.empty_cache()
            else:
                raise
    logger.info(f"Batch size: {batch_size}")

    # Build model
    model = build_model(num_classes=NUM_CLASSES, dropout=0.0, device=device)

    # Check for existing Coswara checkpoint to resume
    COSWARA_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    last_coswara_ckpt = COSWARA_CHECKPOINT_DIR / "last_model_coswara_gpu.pth"
    start_epoch = 0
    best_val_loss = float("inf")
    epochs_no_improve = 0

    if last_coswara_ckpt.exists():
        logger.info(f"Resuming from Coswara checkpoint: {last_coswara_ckpt}")
        try:
            ckpt = torch.load(last_coswara_ckpt, map_location="cpu")
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            start_epoch = ckpt.get("epoch", 0)
            best_val_loss = ckpt.get("best_val_loss", float("inf"))
            logger.info(f"Resumed from epoch {start_epoch}, best_val_loss={best_val_loss:.4f}")
        except Exception as e:
            logger.error(f"Failed to resume: {e}, starting fresh")
            start_epoch = 0
            best_val_loss = float("inf")
    else:
        # Load pretrained ICBHI weights if no Coswara checkpoint
        logger.info(f"Loading pretrained ICBHI weights from {COSWARA_CKPT_PATH}")
        try:
            ckpt = torch.load(COSWARA_CKPT_PATH, map_location="cpu")
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            logger.info("Pretrained ICBHI weights loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load pretrained weights: {e}")
            return

    model.to(device)

    # Setup optimizer, scheduler, scaler based on current phase
    if start_epoch < COSWARA_PHASE1_EPOCHS:
        logger.info(f"Phase 1: Freeze backbone (epochs 1-{COSWARA_PHASE1_EPOCHS})")
        freeze_backbone(model)
        optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=COSWARA_FINETUNE_LR,
            weight_decay=1e-4
        )
    else:
        logger.info(f"Phase 2: Unfreeze all layers (resumed after phase 1)")
        unfreeze_all(model)
        optimizer = optim.AdamW(model.parameters(), lr=COSWARA_FINETUNE_LR, weight_decay=1e-4)

    # Load optimizer/scheduler state if resuming
    if last_coswara_ckpt.exists():
        try:
            ckpt = torch.load(last_coswara_ckpt, map_location="cpu")
            if "optimizer_state_dict" in ckpt and ckpt["optimizer_state_dict"]:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in ckpt and ckpt["scheduler_state_dict"]:
                scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-7
                )
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            else:
                scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-7
                )
        except Exception as e:
            logger.warning(f"Could not load optimizer/scheduler state: {e}")
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-7
            )
    else:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-7
        )

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    logger.info(f"Starting training from epoch {start_epoch+1} to {COSWARA_EPOCHS}")
    logger.info(f"Model device: {next(model.parameters()).device}")
    logger.info(f"Train dataset size: {len(train_dataset)}, Val size: {len(val_dataset)}")
    # Training loop
    for epoch in range(start_epoch, COSWARA_EPOCHS):
        # Transition from phase 1 to phase 2
        if epoch == COSWARA_PHASE1_EPOCHS and start_epoch < COSWARA_PHASE1_EPOCHS:
            logger.info("Phase 2: Unfreeze all layers for full fine-tuning")
            unfreeze_all(model)
            optimizer = optim.AdamW(model.parameters(), lr=COSWARA_FINETUNE_LR, weight_decay=1e-4)
            # Reload scheduler with new optimizer
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-7
            )
            logger.info("Optimizer reset for full fine-tuning")

        epoch_start = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, logger, epoch + 1
        )
        val_loss, val_f1, val_metrics = validate(model, val_loader, criterion, device, logger, epoch + 1)
        epoch_time = time.time() - epoch_start

        current_lr = optimizer.param_groups[0]["lr"]
        logger.info(
            f"Epoch {epoch+1}/{COSWARA_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.1f}% | "
            f"Val Loss: {val_loss:.4f} | Val F1: {val_f1*100:.2f}% | "
            f"LR: {current_lr:.2e} | Time: {epoch_time:.1f}s | "
            f"GPU: {get_gpu_memory_mb():.0f}MB"
        )

        scheduler.step(val_loss)
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_loss": best_val_loss,
                "num_classes": NUM_CLASSES,
                "class_names": CLASS_NAMES,
            }, COSWARA_CHECKPOINT_DIR / "best_model_coswara_gpu.pth")
            logger.info("Saved best Coswara model")
        else:
            epochs_no_improve += 1

        # Save last model every epoch
        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "num_classes": NUM_CLASSES,
            "class_names": CLASS_NAMES,
        }, COSWARA_CHECKPOINT_DIR / "last_model_coswara_gpu.pth")

        # Save checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_loss": best_val_loss,
                "num_classes": NUM_CLASSES,
                "class_names": CLASS_NAMES,
            }, COSWARA_CHECKPOINT_DIR / f"epoch_{epoch+1:03d}_coswara.pth")

        if epochs_no_improve >= COSWARA_EARLY_STOP_PATIENCE:
            logger.info(f"Early stopping at epoch {epoch+1}")
            break

        if device.type == "cuda":
            torch.cuda.empty_cache()

    logger.info("=" * 60)
    logger.info("FINE-TUNING COMPLETE")
    logger.info(f"Best Val Loss: {best_val_loss:.4f}")
    logger.info("=" * 60)


if __name__ == "__main__":
    try:
        finetune()
    except Exception as e:
        import traceback
        logger = setup_logging(Path("training_log_coswara.txt"))
        logger.error(f"Fatal error during fine-tuning: {e}")
        logger.error(traceback.format_exc())
        raise
