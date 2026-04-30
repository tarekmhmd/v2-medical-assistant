import os
import random
import torch
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent

# ========== BINARY CLASS CONFIGURATION ==========
NUM_CLASSES = 2
CLASS_NAMES = ["Healthy", "Respiratory_Condition"]
LABEL_MAP = {"Healthy": 0, "Respiratory_Condition": 1}

# ========== AUDIO PREPROCESSING ==========
SAMPLE_RATE = 16000
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 512
MAX_AUDIO_SEC = 10
TARGET_SHAPE = (N_MELS, 313)

# ========== DATA PATHS ==========
# ICBHI Dataset
ICBHI_TRAIN_AUDIO = PROJECT_ROOT.parent / "data" / "sound" / "train"
ICBHI_VAL_AUDIO = PROJECT_ROOT.parent / "data" / "sound" / "val"
ICBHI_TEST_AUDIO = PROJECT_ROOT.parent / "data" / "sound" / "test"
ICBHI_ANNOTATION_DIR = (
    PROJECT_ROOT.parent / "data" / "sound" / "Respiratory_Sound_Database"
    / "Respiratory_Sound_Database" / "audio_and_txt_files"
)

# Coswara Dataset
COSWARA_AUDIO_DIR = PROJECT_ROOT.parent / "data" / "coswara" / "audio"
COSWARA_METADATA_DIR = PROJECT_ROOT.parent / "data" / "coswara" / "metadata"

# ========== TRAINING CONFIGURATION ==========
BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
DROPOUT = 0.5
GRADIENT_CLIP_NORM = 1.0
EARLY_STOPPING_PATIENCE = 15
SCHEDULER_PATIENCE = 5
SCHEDULER_FACTOR = 0.5
MIN_LR = 1e-7
SEED = 42
NUM_WORKERS = 0
PIN_MEMORY = True

# ========== UNIFIED DATASET CONFIG ==========
UNIFIED_TRAIN_DATASETS = [
    {"type": "icbhi", "split": "train", "augment": True},
    {"type": "coswara", "split": "train", "augment": True},
]
UNIFIED_VAL_DATASETS = [
    {"type": "icbhi", "split": "val", "augment": False},
    {"type": "coswara", "split": "val", "augment": False},
]
UNIFIED_TEST_DATASETS = [
    {"type": "icbhi", "split": "test", "augment": False},
]

# ========== CHECKPOINT CONFIG ==========
CHECKPOINT_DIR = PROJECT_ROOT.parent / "exported_checkpoints"
BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model_binary.pth"
LAST_MODEL_PATH = CHECKPOINT_DIR / "last_model_binary.pth"
LOG_DIR = PROJECT_ROOT / "logs"


def set_seed(seed=SEED):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
