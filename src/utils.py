"""
Utility functions for multimodal fusion experiments.
"""

import numpy as np
import torch
import random
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix, cohen_kappa_score
import json
import os


def set_seed(seed=42):
    """
    Set random seed for reproducibility.

    Args:
        seed (int): Random seed
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_metrics(y_true, y_pred, y_probs=None, class_names=None):
    """
    Compute comprehensive classification metrics.

    Args:
        y_true (np.ndarray): True labels
        y_pred (np.ndarray): Predicted labels
        y_probs (np.ndarray): Prediction probabilities (optional)
        class_names (list): Class names for reporting

    Returns:
        dict: Dictionary of metrics
    """
    if class_names is None:
        class_names = ['Low', 'Moderate', 'High']

    metrics = {}

    # Overall metrics
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['macro_f1'] = f1_score(y_true, y_pred, average='macro')
    metrics['weighted_f1'] = f1_score(y_true, y_pred, average='weighted')
    metrics['cohen_kappa'] = cohen_kappa_score(y_true, y_pred)

    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=[0, 1, 2]
    )

    for i, class_name in enumerate(class_names):
        metrics[f'{class_name}_precision'] = precision[i]
        metrics[f'{class_name}_recall'] = recall[i]
        metrics[f'{class_name}_f1'] = f1[i]
        metrics[f'{class_name}_support'] = int(support[i])

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    metrics['confusion_matrix'] = cm.tolist()

    return metrics


def save_metrics(metrics, filepath):
    """
    Save metrics to JSON file.

    Args:
        metrics (dict): Metrics dictionary
        filepath (str): Output file path
    """
    # Convert numpy types to Python types for JSON serialization
    def convert_to_serializable(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    serializable_metrics = {k: convert_to_serializable(v) for k, v in metrics.items()}

    with open(filepath, 'w') as f:
        json.dump(serializable_metrics, f, indent=2)

    print(f"Metrics saved to {filepath}")


def load_metrics(filepath):
    """
    Load metrics from JSON file.

    Args:
        filepath (str): Input file path

    Returns:
        dict: Metrics dictionary
    """
    with open(filepath, 'r') as f:
        metrics = json.load(f)
    return metrics


def print_metrics(metrics, title="Metrics"):
    """
    Pretty print metrics.

    Args:
        metrics (dict): Metrics dictionary
        title (str): Title for printout
    """
    print("\n" + "="*80)
    print(f"{title}")
    print("="*80)

    # Overall metrics
    print("\nOverall Performance:")
    print(f"  Accuracy:       {metrics.get('accuracy', 0.0):.4f}")
    print(f"  Macro F1:       {metrics.get('macro_f1', 0.0):.4f}")
    print(f"  Weighted F1:    {metrics.get('weighted_f1', 0.0):.4f}")
    print(f"  Cohen's Kappa:  {metrics.get('cohen_kappa', 0.0):.4f}")

    # Per-class metrics
    print("\nPer-Class Performance:")
    class_names = ['Low', 'Moderate', 'High']

    print(f"\n{'Class':<12} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Support':<10}")
    print("-"*80)

    for class_name in class_names:
        precision = metrics.get(f'{class_name}_precision', 0.0)
        recall = metrics.get(f'{class_name}_recall', 0.0)
        f1 = metrics.get(f'{class_name}_f1', 0.0)
        support = metrics.get(f'{class_name}_support', 0)

        print(f"{class_name:<12} {precision:<12.4f} {recall:<12.4f} {f1:<12.4f} {support:<10}")

    # Confusion matrix
    if 'confusion_matrix' in metrics:
        print("\nConfusion Matrix:")
        cm = np.array(metrics['confusion_matrix'])
        print(f"{'':>12} {'Pred Low':<12} {'Pred Mod':<12} {'Pred High':<12}")
        print("-"*80)
        for i, class_name in enumerate(class_names):
            row_str = f"True {class_name:<8}"
            for j in range(3):
                row_str += f" {cm[i, j]:<12}"
            print(row_str)

    print("="*80)


class EarlyStopping:
    """
    Early stopping to stop training when validation metric stops improving.
    """

    def __init__(self, patience=15, min_delta=0.0, mode='max', verbose=True):
        """
        Initialize early stopping.

        Args:
            patience (int): Number of epochs to wait before stopping
            min_delta (float): Minimum change to qualify as improvement
            mode (str): 'max' for metrics to maximize (F1), 'min' for metrics to minimize (loss)
            verbose (bool): Print messages
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose

        self.counter = 0
        self.best_score = None
        self.early_stop = False

        if mode == 'max':
            self.monitor_op = np.greater
            self.best_score = -np.inf
        else:
            self.monitor_op = np.less
            self.best_score = np.inf

    def __call__(self, current_score):
        """
        Check if training should stop.

        Args:
            current_score (float): Current metric value

        Returns:
            bool: True if training should stop
        """
        if self.mode == 'max':
            score_improved = current_score > (self.best_score + self.min_delta)
        else:
            score_improved = current_score < (self.best_score - self.min_delta)

        if score_improved:
            if self.verbose:
                print(f"Validation metric improved: {self.best_score:.4f} → {current_score:.4f}")
            self.best_score = current_score
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter}/{self.patience}")

            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print("Early stopping triggered!")
                return True

        return False

    def reset(self):
        """Reset early stopping."""
        self.counter = 0
        self.early_stop = False
        if self.mode == 'max':
            self.best_score = -np.inf
        else:
            self.best_score = np.inf


def save_checkpoint(model, optimizer, epoch, metrics, filepath):
    """
    Save model checkpoint.

    Args:
        model (nn.Module): PyTorch model
        optimizer (Optimizer): PyTorch optimizer
        epoch (int): Current epoch
        metrics (dict): Metrics dictionary
        filepath (str): Output file path
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics
    }

    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(filepath, model, optimizer=None):
    """
    Load model checkpoint.

    Args:
        filepath (str): Checkpoint file path
        model (nn.Module): PyTorch model
        optimizer (Optimizer): PyTorch optimizer (optional)

    Returns:
        tuple: (epoch, metrics)
    """
    checkpoint = torch.load(filepath, map_location='cpu')

    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    epoch = checkpoint.get('epoch', 0)
    metrics = checkpoint.get('metrics', {})

    print(f"Checkpoint loaded from {filepath}")
    print(f"  Epoch: {epoch}")
    print(f"  Validation Macro F1: {metrics.get('val_macro_f1', 'N/A')}")

    return epoch, metrics


def create_dirs(dirs):
    """
    Create directories if they don't exist.

    Args:
        dirs (list): List of directory paths
    """
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)


if __name__ == "__main__":
    # Test metrics computation
    print("Testing metrics computation...")

    y_true = np.array([0, 1, 2, 1, 1, 2, 0, 1, 2, 1])
    y_pred = np.array([0, 1, 2, 1, 2, 2, 0, 1, 1, 1])

    metrics = compute_metrics(y_true, y_pred)
    print_metrics(metrics, title="Test Metrics")

    # Test early stopping
    print("\nTesting early stopping...")
    early_stopping = EarlyStopping(patience=3, mode='max', verbose=True)

    scores = [0.5, 0.55, 0.56, 0.55, 0.54, 0.53, 0.52]
    for i, score in enumerate(scores):
        print(f"\nEpoch {i+1}, Score: {score:.3f}")
        should_stop = early_stopping(score)
        if should_stop:
            print("Training stopped!")
            break
