# src/config.py
import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
SAVED_DIR = os.path.join(BASE_DIR, "saved_models")
LOG_DIR = os.path.join(BASE_DIR, "experiments", "logs")

# Train params
RANDOM_SEED = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.2  # fraction of train for val (optional)
BATCH_SIZE = 64
EPOCHS = 50

# CNN params
CNN_LR = 5e-4
CNN_DROPOUT_CONV = 0.2
CNN_DROPOUT_FC = 0.5
