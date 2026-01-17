from pathlib import Path

import torch

ROOT_DIR = Path(__file__).parent.parent
PROCESSED_DIR = ROOT_DIR / "data"/"processed"
RAW_DIR = ROOT_DIR / "data"/"raw"
LOGS_DIR = ROOT_DIR / "logs"
MODELS_DIR = ROOT_DIR / "models"

SEQ_LEN=500
BATCH_SIZE=64
NUM_WORKERS=4
EMBEDDING_DIM=128
HIDDEN_DIM=256
EPOCH=15
LEARNING_RATE=1e-4

DEVICE="cuda" if torch.cuda.is_available() else "cpu"