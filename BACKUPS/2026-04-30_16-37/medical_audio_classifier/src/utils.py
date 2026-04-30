import logging
import torch
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, confusion_matrix
)
from config import CHECKPOINT_DIR, BEST_MODEL_PATH, LAST_MODEL_PATH, NUM_CLASSES, CLASS_NAMES


def setup_logging(log_file=None):
    if log_file is None:
        log_file = Path("logs/training.log")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("medical_audio")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(str(log_file))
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
    return torch.FloatTensor(weights)


def compute_metrics(labels, preds, probs=None):
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="binary")
    precision = precision_score(labels, preds, average="binary")
    recall = recall_score(labels, preds, average="binary")
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    roc_auc = 0.0
    if probs is not None and len(np.unique(labels)) > 1:
        roc_auc = roc_auc_score(labels, probs)
    return {
        "accuracy": acc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist()
    }


def save_checkpoint(model, optimizer, scheduler, epoch, best_f1, is_best, logger):
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "best_f1": best_f1,
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
    }
    torch.save(state, LAST_MODEL_PATH)
    logger.info(f"Saved last model to {LAST_MODEL_PATH}")
    if is_best:
        torch.save(state, BEST_MODEL_PATH)
        logger.info(f"Saved best model to {BEST_MODEL_PATH}")


def load_checkpoint(model, optimizer, scheduler, device, logger):
    if not LAST_MODEL_PATH.exists():
        logger.info("No checkpoint found, starting fresh training")
        return 0, 0.0
    try:
        ckpt = torch.load(LAST_MODEL_PATH, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler and ckpt["scheduler_state_dict"]:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        logger.info(f"Resumed from epoch {ckpt['epoch']}, best F1: {ckpt['best_f1']:.4f}")
        return ckpt["epoch"], ckpt["best_f1"]
    except Exception as e:
        logger.error(f"Failed to load checkpoint: {e}, starting fresh")
        return 0, 0.0


def get_gpu_memory_mb():
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / (1024 ** 2)
    return 0.0
