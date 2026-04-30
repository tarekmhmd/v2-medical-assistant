import os
import logging
import shutil
import torch
import numpy as np
from pathlib import Path
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix, accuracy_score
from config import CHECKPOINT_DIR, CLASS_NAMES, NUM_CLASSES, MAX_CHECKPOINTS, LOG_FILE


def setup_logging(log_file=None):
    if log_file is None:
        log_file = LOG_FILE
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("respiratory")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(str(log_file), mode="a")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        torch.backends.cudnn.benchmark = True
        torch.cuda.empty_cache()
        return device, name, mem
    return torch.device("cpu"), "CPU", 0.0


def compute_class_weights(dataset):
    from collections import Counter

    labels = [s["label"] for s in dataset.samples]
    counts = Counter(labels)
    total = len(labels)
    weights = []
    for i in range(NUM_CLASSES):
        c = counts.get(i, 1)
        weights.append(total / (NUM_CLASSES * c))
    w = torch.FloatTensor(weights)
    w = w / w.sum() * NUM_CLASSES
    return w


def save_checkpoint(model, optimizer, scheduler, epoch, best_val_loss, is_best, logger):
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "best_val_loss": best_val_loss,
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
    }

    last_path = CHECKPOINT_DIR / "last_model.pth"
    try:
        torch.save(state, str(last_path))
        logger.info(f"Saved last checkpoint: {last_path}")
    except Exception as e:
        logger.error(f"Failed to save last checkpoint: {e}")

    if is_best:
        best_path = CHECKPOINT_DIR / "best_model.pth"
        try:
            torch.save(state, str(best_path))
            logger.info(f"Saved best checkpoint: {best_path}")
        except Exception as e:
            logger.error(f"Failed to save best checkpoint: {e}")

    _rotate_checkpoints(logger)


def _rotate_checkpoints(logger):
    checkpoints = sorted(CHECKPOINT_DIR.glob("epoch_*.pth"), key=lambda p: p.stat().st_mtime)
    while len(checkpoints) > MAX_CHECKPOINTS:
        oldest = checkpoints.pop(0)
        try:
            oldest.unlink()
            logger.info(f"Rotated old checkpoint: {oldest}")
        except Exception:
            pass


def save_epoch_checkpoint(model, optimizer, scheduler, epoch, best_val_loss, logger):
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    path = CHECKPOINT_DIR / f"epoch_{epoch:03d}.pth"
    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "best_val_loss": best_val_loss,
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
    }
    try:
        torch.save(state, str(path))
    except Exception as e:
        logger.error(f"Failed to save epoch checkpoint: {e}")
    _rotate_checkpoints(logger)


def load_checkpoint(model, optimizer, scheduler, device, logger):
    best_path = CHECKPOINT_DIR / "best_model.pth"
    last_path = CHECKPOINT_DIR / "last_model.pth"

    load_path = None
    if last_path.exists():
        load_path = last_path
    elif best_path.exists():
        load_path = best_path

    if load_path is None:
        logger.info("No checkpoint found, starting fresh training")
        return 0, float("inf")

    logger.info(f"Loading checkpoint: {load_path}")
    try:
        ckpt = torch.load(str(load_path), map_location="cpu", weights_only=False)
    except Exception as e:
        logger.error(f"Failed to load checkpoint: {e}, starting fresh")
        return 0, float("inf")

    saved_keys = set(ckpt["model_state_dict"].keys())
    model_keys = set(model.state_dict().keys())

    if saved_keys != model_keys:
        logger.warning(f"Checkpoint architecture mismatch! Saved={len(saved_keys)} keys, Model={len(model_keys)} keys")
        logger.warning("Starting fresh training with new architecture")
        return 0, float("inf")

    try:
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
    except Exception as e:
        logger.error(f"Failed to load model weights: {e}, starting fresh")
        return 0, float("inf")

    if optimizer and "optimizer_state_dict" in ckpt and ckpt["optimizer_state_dict"] is not None:
        try:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            for param_group in optimizer.param_groups:
                param_group["lr"] = max(param_group["lr"], 1e-6)
        except Exception as e:
            logger.warning(f"Could not load optimizer state: {e}")

    if scheduler and "scheduler_state_dict" in ckpt and ckpt["scheduler_state_dict"] is not None:
        try:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        except Exception as e:
            logger.warning(f"Could not load scheduler state: {e}")

    epoch = ckpt.get("epoch", 0)
    best_val_loss = ckpt.get("best_val_loss", float("inf"))

    model.to(device)

    sd = model.state_dict()
    has_nan = any(torch.isnan(v).any().item() for v in sd.values() if v.is_floating_point())
    has_inf = any(torch.isinf(v).any().item() for v in sd.values() if v.is_floating_point())
    if has_nan or has_inf:
        logger.warning(f"Checkpoint contains NaN={has_nan} or Inf={has_inf}, starting fresh")
        model.apply(_reset_weights)
        return 0, float("inf")

    logger.info(f"Resumed from epoch {epoch}, best_val_loss={best_val_loss:.4f}")
    return epoch, best_val_loss


def _reset_weights(m):
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
    elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
        m.reset_running_stats()


def compute_metrics(labels, preds):
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="macro", zero_division=0)
    prec = precision_score(labels, preds, average="macro", zero_division=0)
    rec = recall_score(labels, preds, average="macro", zero_division=0)
    cm = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))
    return {"accuracy": acc, "f1": f1, "precision": prec, "recall": rec, "confusion_matrix": cm}


def get_gpu_memory_mb():
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / (1024 ** 2)
    return 0.0


def check_disk_space(path, min_gb=2.0):
    try:
        usage = shutil.disk_usage(str(path))
        free_gb = usage.free / (1024 ** 3)
        return free_gb >= min_gb, free_gb
    except Exception:
        return True, 0.0


from torch import nn
