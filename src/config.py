"""
Configuration file for Early Fusion MLP training.
Contains hyperparameters, paths, and training settings.
"""

import torch

# ==========================================
# PATHS
# ==========================================

DATA_PATH = "../spatial_analysis/multimodal_aligned_dataset.csv"
FEATURES_DIR = "features"
CHECKPOINTS_DIR = "checkpoints"
RESULTS_DIR = "results"
VIZ_DIR = "visualizations"

# ==========================================
# FEATURE DIMENSIONS
# ==========================================

# Input feature dimensions
EMBEDDING_DIM = 384      # SentenceTransformer 'all-MiniLM-L6-v2'
SATELLITE_DIM = 4        # no_damage%, minor%, major%, destroyed%
EMOTION_DIM = 8          # One-hot encoded emotions
SENTIMENT_DIM = 4        # neg, neu, pos, compound

# Total input dimension for full fusion
FULL_INPUT_DIM = EMBEDDING_DIM + SATELLITE_DIM + EMOTION_DIM + SENTIMENT_DIM  # 400

# ==========================================
# MODEL ARCHITECTURE
# ==========================================

HIDDEN_DIMS = [256, 128, 64]  # Three hidden layers
DROPOUT_RATES = [0.3, 0.3, 0.2]  # Dropout after each hidden layer
NUM_CLASSES = 3  # Low, Moderate, High

# ==========================================
# TRAINING HYPERPARAMETERS
# ==========================================

BATCH_SIZE = 32
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 15

# Class weights for imbalanced dataset
# Low (69, 4.1%), Moderate (1,293, 76.5%), High (328, 19.4%)
# Weights calculated as: median_count / class_count
CLASS_WEIGHTS = torch.tensor([6.12, 0.44, 1.72])

# ==========================================
# DATA SPLITS
# ==========================================

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42

# ==========================================
# EMOTION CATEGORIES
# ==========================================

EMOTION_CATEGORIES = [
    'fear',
    'positive',
    'trust',
    'anger',
    'negative',
    'sadness',
    'surprise',
    'anticipation'
]

# ==========================================
# DEVICE
# ==========================================

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==========================================
# LOGGING
# ==========================================

LOG_INTERVAL = 10  # Log every N batches
SAVE_BEST_ONLY = True

# ==========================================
# ABLATION EXPERIMENT CONFIGURATIONS
# ==========================================

ABLATION_CONFIGS = {
    "satellite_only": {
        "input_dim": SATELLITE_DIM,
        "hidden_dims": [32, 16],
        "dropout_rates": [0.3, 0.2],
        "description": "Satellite damage features only (4 dims)"
    },
    "embeddings_only": {
        "input_dim": EMBEDDING_DIM,
        "hidden_dims": [256, 128],
        "dropout_rates": [0.3, 0.2],
        "description": "Tweet embeddings only (384 dims)"
    },
    "affective_only": {
        "input_dim": EMOTION_DIM + SENTIMENT_DIM,
        "hidden_dims": [32, 16],
        "dropout_rates": [0.3, 0.2],
        "description": "Emotion + sentiment only (12 dims)"
    },
    "tweet_satellite": {
        "input_dim": EMBEDDING_DIM + SATELLITE_DIM,
        "hidden_dims": [256, 128, 64],
        "dropout_rates": [0.3, 0.3, 0.2],
        "description": "Tweet embeddings + satellite (388 dims)"
    },
    "full_fusion": {
        "input_dim": FULL_INPUT_DIM,
        "hidden_dims": HIDDEN_DIMS,
        "dropout_rates": DROPOUT_RATES,
        "description": "Full multimodal fusion (400 dims)"
    }
}

# ==========================================
# SENTENCETRANSFORMER SETTINGS
# ==========================================

SENTENCE_TRANSFORMER_MODEL = 'all-MiniLM-L6-v2'
EMBEDDING_BATCH_SIZE = 32  # For batch processing during feature extraction
