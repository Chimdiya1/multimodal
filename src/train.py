"""
Training functions for early fusion MLP.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import time
from utils import compute_metrics, EarlyStopping, save_checkpoint
from evaluate import evaluate_model


def train_epoch(model, dataloader, criterion, optimizer, device, log_interval=10):
    """
    Train for one epoch.

    Args:
        model (nn.Module): Model to train
        dataloader (DataLoader): Training data loader
        criterion (nn.Module): Loss function
        optimizer (Optimizer): Optimizer
        device (torch.device): Device
        log_interval (int): Logging frequency

    Returns:
        dict: Training metrics
    """
    model.train()

    total_loss = 0.0
    all_preds = []
    all_labels = []
    n_batches = 0

    start_time = time.time()

    for batch_idx, batch in enumerate(dataloader):
        # Get batch data
        if isinstance(batch, dict):
            features = batch['features'].to(device)
            labels = batch['labels'].to(device)
        else:
            features, labels, _ = batch
            features = features.to(device)
            labels = labels.to(device)

        # Zero gradients
        optimizer.zero_grad()

        # Forward pass
        logits = model(features)
        loss = criterion(logits, labels)

        # Backward pass
        loss.backward()
        optimizer.step()

        # Track metrics
        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

        n_batches += 1

        # Log progress
        if (batch_idx + 1) % log_interval == 0:
            avg_loss = total_loss / n_batches
            print(f"  Batch {batch_idx+1}/{len(dataloader)} | Loss: {avg_loss:.4f}")

    # Compute epoch metrics
    epoch_time = time.time() - start_time
    avg_loss = total_loss / n_batches

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    from sklearn.metrics import accuracy_score, f1_score
    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')

    metrics = {
        'loss': avg_loss,
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'time': epoch_time
    }

    return metrics


def train_model(model, train_loader, val_loader, criterion, optimizer, device,
                max_epochs=100, early_stopping_patience=15, checkpoint_dir='checkpoints',
                model_name='early_fusion', verbose=True):
    """
    Train model with early stopping.

    Args:
        model (nn.Module): Model to train
        train_loader (DataLoader): Training data loader
        val_loader (DataLoader): Validation data loader
        criterion (nn.Module): Loss function
        optimizer (Optimizer): Optimizer
        device (torch.device): Device
        max_epochs (int): Maximum number of epochs
        early_stopping_patience (int): Early stopping patience
        checkpoint_dir (str): Directory to save checkpoints
        model_name (str): Model name for saving
        verbose (bool): Print progress

    Returns:
        dict: Training history
    """
    import os
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Initialize early stopping
    early_stopping = EarlyStopping(patience=early_stopping_patience, mode='max', verbose=verbose)

    # Training history
    history = {
        'train_loss': [],
        'train_accuracy': [],
        'train_macro_f1': [],
        'val_loss': [],
        'val_accuracy': [],
        'val_macro_f1': [],
        'epochs': []
    }

    best_val_f1 = -np.inf
    best_epoch = 0

    print(f"\nStarting training for {model_name}...")
    print(f"Max epochs: {max_epochs}")
    print(f"Early stopping patience: {early_stopping_patience}")
    print(f"Device: {device}")
    print("-" * 80)

    for epoch in range(max_epochs):
        epoch_start_time = time.time()

        print(f"\nEpoch {epoch+1}/{max_epochs}")
        print("-" * 80)

        # Train
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device)

        print(f"  Train Loss: {train_metrics['loss']:.4f} | "
              f"Accuracy: {train_metrics['accuracy']:.4f} | "
              f"Macro F1: {train_metrics['macro_f1']:.4f}")

        # Validate
        val_results = evaluate_model(model, val_loader, device, criterion)

        print(f"  Val   Loss: {val_results['loss']:.4f} | "
              f"Accuracy: {val_results['accuracy']:.4f} | "
              f"Macro F1: {val_results['macro_f1']:.4f}")

        # Save history
        history['train_loss'].append(train_metrics['loss'])
        history['train_accuracy'].append(train_metrics['accuracy'])
        history['train_macro_f1'].append(train_metrics['macro_f1'])
        history['val_loss'].append(val_results['loss'])
        history['val_accuracy'].append(val_results['accuracy'])
        history['val_macro_f1'].append(val_results['macro_f1'])
        history['epochs'].append(epoch + 1)

        # Check for improvement
        val_f1 = val_results['macro_f1']

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch + 1

            # Save best model
            checkpoint_path = os.path.join(checkpoint_dir, f'{model_name}_best.pth')
            save_checkpoint(model, optimizer, epoch, val_results, checkpoint_path)

        # Early stopping check
        should_stop = early_stopping(val_f1)

        epoch_time = time.time() - epoch_start_time
        print(f"  Epoch time: {epoch_time:.2f}s | Best Val F1: {best_val_f1:.4f} (Epoch {best_epoch})")

        if should_stop:
            print(f"\nEarly stopping triggered at epoch {epoch+1}")
            break

    # Save final model
    final_checkpoint_path = os.path.join(checkpoint_dir, f'{model_name}_final.pth')
    final_val_results = evaluate_model(model, val_loader, device, criterion)
    save_checkpoint(model, optimizer, epoch, final_val_results, final_checkpoint_path)

    print("\n" + "="*80)
    print("TRAINING COMPLETE")
    print("="*80)
    print(f"Best validation Macro F1: {best_val_f1:.4f} (Epoch {best_epoch})")
    print(f"Final validation Macro F1: {final_val_results['macro_f1']:.4f}")
    print(f"Total epochs: {len(history['epochs'])}")

    return history


if __name__ == "__main__":
    # Test training functions
    print("Testing training functions...")

    from model import EarlyFusionMLP
    from dataset import MultimodalDataset, collate_multimodal

    # Create dummy data
    n_samples = 200
    embeddings = np.random.randn(n_samples, 384)
    satellite = np.random.rand(n_samples, 4)
    emotion = np.random.randint(0, 2, (n_samples, 8)).astype(np.float32)
    sentiment = np.random.randn(n_samples, 4)
    labels = np.random.randint(0, 3, n_samples)

    # Create datasets
    train_dataset = MultimodalDataset(
        embeddings[:150], satellite[:150], emotion[:150], sentiment[:150], labels[:150]
    )
    val_dataset = MultimodalDataset(
        embeddings[150:], satellite[150:], emotion[150:], sentiment[150:], labels[150:]
    )

    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, collate_fn=collate_multimodal)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, collate_fn=collate_multimodal)

    # Create model
    model = EarlyFusionMLP()
    device = torch.device('cpu')
    model.to(device)

    # Create optimizer and criterion
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # Test training for 3 epochs
    history = train_model(
        model, train_loader, val_loader, criterion, optimizer, device,
        max_epochs=3, early_stopping_patience=2, model_name='test_model'
    )

    print("\nTraining history:")
    for epoch in range(len(history['epochs'])):
        print(f"Epoch {history['epochs'][epoch]}: "
              f"Train F1={history['train_macro_f1'][epoch]:.4f}, "
              f"Val F1={history['val_macro_f1'][epoch]:.4f}")
