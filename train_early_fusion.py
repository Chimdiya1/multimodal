"""
Train Early Fusion MLP for Multimodal Damage Classification.

Loads cached features and trains the full fusion model.
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import json

# Add src to path
sys.path.append('src')
from config import (
    FEATURES_DIR, CHECKPOINTS_DIR, RESULTS_DIR,
    FULL_INPUT_DIM, HIDDEN_DIMS, DROPOUT_RATES, NUM_CLASSES,
    BATCH_SIZE, LEARNING_RATE, WEIGHT_DECAY, MAX_EPOCHS,
    EARLY_STOPPING_PATIENCE, CLASS_WEIGHTS, DEVICE, LOG_INTERVAL
)
from model import EarlyFusionMLP
from dataset import MultimodalDataset, collate_multimodal
from train import train_model
from evaluate import evaluate_model
from utils import set_seed, create_dirs, compute_metrics, print_metrics, save_metrics

print("="*80)
print(" "*20 + "EARLY FUSION MLP TRAINING")
print("="*80)

# ==========================================
# SETUP
# ==========================================

set_seed(42)
create_dirs([CHECKPOINTS_DIR, RESULTS_DIR])

print(f"\nConfiguration:")
print(f"  Features directory: {FEATURES_DIR}")
print(f"  Checkpoints directory: {CHECKPOINTS_DIR}")
print(f"  Results directory: {RESULTS_DIR}")
print(f"  Device: {DEVICE}")
print(f"\nModel architecture:")
print(f"  Input dimension: {FULL_INPUT_DIM}")
print(f"  Hidden dimensions: {HIDDEN_DIMS}")
print(f"  Dropout rates: {DROPOUT_RATES}")
print(f"  Output classes: {NUM_CLASSES}")
print(f"\nTraining hyperparameters:")
print(f"  Batch size: {BATCH_SIZE}")
print(f"  Learning rate: {LEARNING_RATE}")
print(f"  Weight decay: {WEIGHT_DECAY}")
print(f"  Max epochs: {MAX_EPOCHS}")
print(f"  Early stopping patience: {EARLY_STOPPING_PATIENCE}")
print(f"  Class weights: {CLASS_WEIGHTS.tolist()}")

# ==========================================
# LOAD FEATURES
# ==========================================

print("\n" + "-"*80)
print("STEP 1: Loading Cached Features")
print("-"*80)

# Load features
embeddings = np.load(os.path.join(FEATURES_DIR, 'embeddings.npy'))
satellite = np.load(os.path.join(FEATURES_DIR, 'satellite.npy'))
emotion = np.load(os.path.join(FEATURES_DIR, 'emotion.npy'))
sentiment = np.load(os.path.join(FEATURES_DIR, 'sentiment.npy'))
labels = np.load(os.path.join(FEATURES_DIR, 'labels.npy'))

# Load split indices
train_indices = np.load(os.path.join(FEATURES_DIR, 'train_indices.npy'))
val_indices = np.load(os.path.join(FEATURES_DIR, 'val_indices.npy'))
test_indices = np.load(os.path.join(FEATURES_DIR, 'test_indices.npy'))

print(f"Loaded features:")
print(f"  Embeddings: {embeddings.shape}")
print(f"  Satellite: {satellite.shape}")
print(f"  Emotion: {emotion.shape}")
print(f"  Sentiment: {sentiment.shape}")
print(f"  Labels: {labels.shape}")

print(f"\nSplit indices:")
print(f"  Train: {len(train_indices)}")
print(f"  Val: {len(val_indices)}")
print(f"  Test: {len(test_indices)}")

# ==========================================
# CREATE DATASETS
# ==========================================

print("\n" + "-"*80)
print("STEP 2: Creating PyTorch Datasets")
print("-"*80)

train_dataset = MultimodalDataset(
    embeddings[train_indices],
    satellite[train_indices],
    emotion[train_indices],
    sentiment[train_indices],
    labels[train_indices],
    train_indices
)

val_dataset = MultimodalDataset(
    embeddings[val_indices],
    satellite[val_indices],
    emotion[val_indices],
    sentiment[val_indices],
    labels[val_indices],
    val_indices
)

test_dataset = MultimodalDataset(
    embeddings[test_indices],
    satellite[test_indices],
    emotion[test_indices],
    sentiment[test_indices],
    labels[test_indices],
    test_indices
)

print(f"Train dataset: {len(train_dataset)} samples")
print(f"Val dataset: {len(val_dataset)} samples")
print(f"Test dataset: {len(test_dataset)} samples")

# Create dataloaders
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_multimodal,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_multimodal,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_multimodal,
    num_workers=0
)

print(f"\nDataloaders created:")
print(f"  Train batches: {len(train_loader)}")
print(f"  Val batches: {len(val_loader)}")
print(f"  Test batches: {len(test_loader)}")

# ==========================================
# CREATE MODEL
# ==========================================

print("\n" + "-"*80)
print("STEP 3: Creating Model")
print("-"*80)

model = EarlyFusionMLP(
    input_dim=FULL_INPUT_DIM,
    hidden_dims=HIDDEN_DIMS,
    dropout_rates=DROPOUT_RATES,
    num_classes=NUM_CLASSES
)

print(model.get_architecture_summary())

model = model.to(DEVICE)

# ==========================================
# CREATE OPTIMIZER AND CRITERION
# ==========================================

print("\n" + "-"*80)
print("STEP 4: Creating Optimizer and Loss Function")
print("-"*80)

criterion = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS.to(DEVICE))
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

print(f"Loss function: CrossEntropyLoss with class weights {CLASS_WEIGHTS.tolist()}")
print(f"Optimizer: AdamW (lr={LEARNING_RATE}, weight_decay={WEIGHT_DECAY})")

# ==========================================
# TRAIN MODEL
# ==========================================

print("\n" + "-"*80)
print("STEP 5: Training Model")
print("-"*80)

history = train_model(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    criterion=criterion,
    optimizer=optimizer,
    device=DEVICE,
    max_epochs=MAX_EPOCHS,
    early_stopping_patience=EARLY_STOPPING_PATIENCE,
    checkpoint_dir=CHECKPOINTS_DIR,
    model_name='early_fusion_mlp',
    verbose=True
)

# Save training history
history_path = os.path.join(RESULTS_DIR, 'training_history.json')
with open(history_path, 'w') as f:
    json.dump(history, f, indent=2)

print(f"\nTraining history saved to {history_path}")

# ==========================================
# EVALUATE ON TEST SET
# ==========================================

print("\n" + "-"*80)
print("STEP 6: Evaluating on Test Set")
print("-"*80)

# Load best model
best_checkpoint = torch.load(
    os.path.join(CHECKPOINTS_DIR, 'early_fusion_mlp_best.pth'),
    map_location=DEVICE,
    weights_only=False  # PyTorch 2.6+ compatibility
)
model.load_state_dict(best_checkpoint['model_state_dict'])

print("Loaded best model checkpoint")

# Evaluate
test_results = evaluate_model(model, test_loader, DEVICE, criterion)

print(f"\nTest Set Results:")
print(f"  Loss: {test_results['loss']:.4f}")
print(f"  Accuracy: {test_results['accuracy']:.4f}")
print(f"  Macro F1: {test_results['macro_f1']:.4f}")
print(f"  Weighted F1: {test_results['weighted_f1']:.4f}")

# Compute detailed metrics
detailed_metrics = compute_metrics(
    test_results['labels'],
    test_results['predictions'],
    test_results['probabilities']
)

print_metrics(detailed_metrics, title="Detailed Test Metrics")

# Save test metrics
test_metrics_path = os.path.join(RESULTS_DIR, 'test_metrics.json')
save_metrics(detailed_metrics, test_metrics_path)

# Save predictions
predictions_df = pd.DataFrame({
    'index': test_results['indices'],
    'true_label': test_results['labels'],
    'predicted_label': test_results['predictions'],
    'prob_low': test_results['probabilities'][:, 0],
    'prob_moderate': test_results['probabilities'][:, 1],
    'prob_high': test_results['probabilities'][:, 2]
})

predictions_path = os.path.join(RESULTS_DIR, 'test_predictions.csv')
predictions_df.to_csv(predictions_path, index=False)
print(f"\nTest predictions saved to {predictions_path}")

# ==========================================
# PLOT LEARNING CURVES
# ==========================================

print("\n" + "-"*80)
print("STEP 7: Plotting Learning Curves")
print("-"*80)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot loss
axes[0].plot(history['epochs'], history['train_loss'], label='Train Loss', marker='o')
axes[0].plot(history['epochs'], history['val_loss'], label='Val Loss', marker='s')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].set_title('Training and Validation Loss')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot F1
axes[1].plot(history['epochs'], history['train_macro_f1'], label='Train Macro F1', marker='o')
axes[1].plot(history['epochs'], history['val_macro_f1'], label='Val Macro F1', marker='s')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Macro F1')
axes[1].set_title('Training and Validation Macro F1')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
learning_curves_path = os.path.join(RESULTS_DIR, 'learning_curves.png')
plt.savefig(learning_curves_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"Learning curves saved to {learning_curves_path}")

# ==========================================
# SUMMARY
# ==========================================

print("\n" + "="*80)
print("TRAINING COMPLETE")
print("="*80)

print(f"\nFinal Results:")
print(f"  Best Validation Macro F1: {max(history['val_macro_f1']):.4f}")
print(f"  Test Macro F1: {test_results['macro_f1']:.4f}")
print(f"  Test Accuracy: {test_results['accuracy']:.4f}")

print(f"\nOutput files:")
print(f"  Best model: {CHECKPOINTS_DIR}/early_fusion_mlp_best.pth")
print(f"  Training history: {history_path}")
print(f"  Test metrics: {test_metrics_path}")
print(f"  Test predictions: {predictions_path}")
print(f"  Learning curves: {learning_curves_path}")

print("\n" + "="*80)
print("Next step: Run run_ablations.py for ablation experiments")
print("="*80)
