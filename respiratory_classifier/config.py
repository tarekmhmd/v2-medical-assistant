import os
import random
import torch
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent

SAMPLE_RATE = 16000
N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 512
MAX_AUDIO_SEC = 10
TARGET_SHAPE = (64, 313)

NUM_CLASSES = 4
CLASS_NAMES = ["Normal", "Wheeze", "Crackle", "Crackle_Wheeze"]
LABEL_MAP = {"Normal": 0, "Wheeze": 1, "Crackle": 2, "Crackle_Wheeze": 3}

BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
DROPOUT = 0.3
GRADIENT_CLIP_NORM = 1.0
GRADIENT_ACCUMULATION_STEPS = 2
EARLY_STOPPING_PATIENCE = 15
SCHEDULER_PATIENCE = 5
SCHEDULER_FACTOR = 0.5
MIN_LR = 1e-7

SEED = 42
NUM_WORKERS = 0
PIN_MEMORY = True

CHECKPOINT_DIR = PROJECT_ROOT / "exported_checkpoints"
TRAIN_AUDIO_DIR = PROJECT_ROOT / "data" / "sound" / "train"
VAL_AUDIO_DIR = PROJECT_ROOT / "data" / "sound" / "val"
TEST_AUDIO_DIR = PROJECT_ROOT / "data" / "sound" / "test"
ANNOTATION_DIR = PROJECT_ROOT / "data" / "sound" / "Respiratory_Sound_Database" / "Respiratory_Sound_Database" / "audio_and_txt_files"

# Coswara configs
COSWARA_AUDIO_DIR = PROJECT_ROOT / "data" / "coswara" / "audio"
COSWARA_METADATA_DIR = PROJECT_ROOT / "data" / "coswara" / "metadata"
COSWARA_FINETUNE_LR = 1e-5
COSWARA_BATCH_SIZE = 16
COSWARA_EPOCHS = 50
COSWARA_EARLY_STOP_PATIENCE = 10
COSWARA_CHECKPOINT_DIR = CHECKPOINT_DIR / "coswara_finetune"
COSWARA_PHASE1_EPOCHS = 5  # Freeze backbone for first 5 epochs

LOG_FILE = PROJECT_ROOT / "training_log.txt"

MAX_CHECKPOINTS = 3


def set_seed(seed=SEED):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
