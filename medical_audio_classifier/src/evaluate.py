import sys
import torch
import json
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from config import UNIFIED_TEST_DATASETS, BEST_MODEL_PATH, NUM_CLASSES
from model import build_model
from dataset import UnifiedRespiratoryDataset, collate_fn
from utils import get_device, compute_metrics, setup_logging


def main():
    logger = setup_logging(Path("logs/evaluate.log"))
    logger.info("Starting evaluation...")

    device, _, _ = get_device()
    model = build_model(num_classes=NUM_CLASSES, device=device)
    ckpt = torch.load(BEST_MODEL_PATH, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    test_dataset = UnifiedRespiratoryDataset(UNIFIED_TEST_DATASETS, augment=False)
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=16, shuffle=False, num_workers=0, collate_fn=collate_fn
    )

    all_preds = []
    all_labels = []
    all_probs = []
    with torch.no_grad():
        for batch in test_loader:
            mels = batch["mel"].to(device)
            labels = batch["label"].to(device)
            outputs = model(mels)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    metrics = compute_metrics(all_labels, all_preds, all_probs)
    logger.info("Test Metrics:")
    logger.info(f"Accuracy: {metrics['accuracy']*100:.1f}%")
    logger.info(f"F1 Score: {metrics['f1']*100:.2f}%")
    logger.info(f"Precision: {metrics['precision']*100:.1f}%")
    logger.info(f"Recall: {metrics['recall']*100:.1f}%")
    logger.info(f"ROC-AUC: {metrics['roc_auc']:.3f}")
    logger.info(f"Confusion Matrix: {metrics['confusion_matrix']}")

    with open("logs/test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Saved test metrics to logs/test_metrics.json")


if __name__ == "__main__":
    main()
