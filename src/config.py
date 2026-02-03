"""
Configuration file for Spatio-Temporal Graph Attention Network (ST-GAT)
for Dynamic Intrusion Detection System
"""

import os

# ============================================================================
# Path Configuration
# ============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "Dataset")

# Training Datasets
TRAIN_DATASETS = {
    "primary": os.path.join(DATASET_DIR, "CIC-BCCC-NRC-ACI-IOT-2023"),
    "secondary": os.path.join(DATASET_DIR, "CIC-BCCC-NRC-IoMT-2024"),
}

# Testing Dataset (Completely unseen)
TEST_DATASET = os.path.join(DATASET_DIR, "CIC-BCCC-NRC-Edge-IIoTSet-2022")

# Model save path
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "stgat_model.pt")

# Results directory
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# ============================================================================
# Feature Configuration
# ============================================================================
# Columns to drop (identifier fields)
DROP_COLUMNS = ['Flow ID', 'Src IP', 'Dst IP', 'Timestamp', 'Attack Name']

# IP columns for graph construction
IP_COLUMNS = ['Src IP', 'Dst IP']

# Label column
LABEL_COLUMN = 'Label'

# Timestamp column
TIMESTAMP_COLUMN = 'Timestamp'

# ============================================================================
# Temporal Configuration
# ============================================================================
WINDOW_SIZE = 5  # seconds
STEP_SIZE = 1    # seconds

# Time decay parameter (lambda)
DECAY_RATE = 0.2

# ============================================================================
# Model Hyperparameters
# ============================================================================
# Graph Attention Network
GAT_HIDDEN_DIM = 64
GAT_HEADS = 8
GAT_DROPOUT = 0.3
GAT_LAYERS = 2

# GRU for temporal modeling
GRU_HIDDEN_DIM = 128
GRU_LAYERS = 2
GRU_DROPOUT = 0.3

# Fully connected layer
FC_HIDDEN_DIM = 64

# ============================================================================
# Training Configuration
# ============================================================================
LEARNING_RATE = 1e-3
EPOCHS = 25
BATCH_SIZE = 32
EARLY_STOPPING_PATIENCE = 5

# Class weight for handling imbalance (attack vs benign)
# Will be computed dynamically based on dataset
CLASS_WEIGHT_AUTO = True

# Train/Validation split ratio (temporal split)
TRAIN_VAL_SPLIT = 0.8

# Secondary dataset sampling ratio (to prevent overfitting)
SECONDARY_SAMPLE_RATIO = 0.3

# ============================================================================
# Random Seeds for Reproducibility
# ============================================================================
RANDOM_SEED = 42

# ============================================================================
# Device Configuration
# ============================================================================
import torch
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================================
# Logging Configuration
# ============================================================================
LOG_INTERVAL = 10  # Log every N batches
