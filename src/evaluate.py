"""
Evaluation functions for trained models.
Includes feature importance analysis and detailed metrics computation.
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
import pandas as pd


def evaluate_model(model, dataloader, device, criterion=None):
    """
    Evaluate model on a dataset.

    Args:
        model (nn.Module): PyTorch model
        dataloader (DataLoader): Data loader
        device (torch.device): Device to use
        criterion (nn.Module): Loss function (optional)

    Returns:
        dict: Dictionary containing predictions, labels, loss, and metrics
    """
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []
    all_indices = []
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            # Handle different batch formats
            if isinstance(batch, dict):
                features = batch['features'].to(device)
                labels = batch['labels'].to(device)
                indices = batch['indices']
            else:
                features, labels, indices = batch
                features = features.to(device)
                labels = labels.to(device)

            # Forward pass
            logits = model(features)
            probs = torch.softmax(logits, dim=1)

            # Compute loss if criterion provided
            if criterion is not None:
                loss = criterion(logits, labels)
                total_loss += loss.item()

            # Get predictions
            preds = torch.argmax(logits, dim=1)

            # Store results
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            all_indices.append(indices)

            n_batches += 1

    # Concatenate results
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    all_probs = np.concatenate(all_probs)
    all_indices = np.concatenate(all_indices)

    # Compute metrics
    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    weighted_f1 = f1_score(all_labels, all_preds, average='weighted')

    avg_loss = total_loss / n_batches if criterion is not None else None

    results = {
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': all_probs,
        'indices': all_indices,
        'loss': avg_loss,
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1
    }

    return results


def permutation_importance(model, dataloader, device, n_repeats=10, random_state=42):
    """
    Compute permutation feature importance.

    Shuffles each feature group and measures drop in Macro F1.

    Args:
        model (nn.Module): Trained model
        dataloader (DataLoader): Data loader (should use MultimodalDataset)
        device (torch.device): Device
        n_repeats (int): Number of permutation repeats
        random_state (int): Random seed

    Returns:
        dict: Feature importance scores
    """
    np.random.seed(random_state)
    model.eval()

    # Get baseline performance
    baseline_results = evaluate_model(model, dataloader, device)
    baseline_f1 = baseline_results['macro_f1']

    print(f"Baseline Macro F1: {baseline_f1:.4f}")

    # Feature groups and their index ranges in concatenated vector
    # [embeddings (0:384), satellite (384:388), emotion (388:396), sentiment (396:400)]
    feature_groups = {
        'embeddings': (0, 384),
        'satellite': (384, 388),
        'emotion': (388, 396),
        'sentiment': (396, 400)
    }

    importance_scores = {}

    for group_name, (start_idx, end_idx) in feature_groups.items():
        print(f"\nPermuting {group_name} features (indices {start_idx}:{end_idx})...")

        f1_drops = []

        for repeat in range(n_repeats):
            all_preds = []
            all_labels = []

            with torch.no_grad():
                for batch in dataloader:
                    features = batch['features'].clone().to(device)
                    labels = batch['labels'].to(device)

                    # Permute feature group
                    perm_indices = torch.randperm(features.size(0))
                    features[:, start_idx:end_idx] = features[perm_indices, start_idx:end_idx]

                    # Forward pass
                    logits = model(features)
                    preds = torch.argmax(logits, dim=1)

                    all_preds.append(preds.cpu().numpy())
                    all_labels.append(labels.cpu().numpy())

            # Compute F1 after permutation
            all_preds = np.concatenate(all_preds)
            all_labels = np.concatenate(all_labels)
            permuted_f1 = f1_score(all_labels, all_preds, average='macro')

            # F1 drop
            f1_drop = baseline_f1 - permuted_f1
            f1_drops.append(f1_drop)

        # Average importance across repeats
        mean_importance = np.mean(f1_drops)
        std_importance = np.std(f1_drops)

        importance_scores[group_name] = {
            'mean_f1_drop': mean_importance,
            'std_f1_drop': std_importance,
            'relative_importance': mean_importance / baseline_f1 if baseline_f1 > 0 else 0
        }

        print(f"  Mean F1 drop: {mean_importance:.4f} ± {std_importance:.4f}")
        print(f"  Relative importance: {importance_scores[group_name]['relative_importance']:.2%}")

    return importance_scores


def gradient_based_saliency(model, features, labels, device):
    """
    Compute gradient-based feature saliency.

    Measures how much each input feature contributes to loss via gradients.

    Args:
        model (nn.Module): Trained model
        features (torch.Tensor): Input features [N, feature_dim]
        labels (torch.Tensor): True labels [N]
        device (torch.device): Device

    Returns:
        dict: Saliency scores by feature group
    """
    model.eval()

    features = features.to(device).requires_grad_(True)
    labels = labels.to(device)

    # Forward pass
    logits = model(features)
    loss = nn.CrossEntropyLoss()(logits, labels)

    # Backward pass
    loss.backward()

    # Get gradients
    gradients = features.grad.abs().mean(dim=0).cpu().numpy()

    # Feature groups
    feature_groups = {
        'embeddings': (0, 384),
        'satellite': (384, 388),
        'emotion': (388, 396),
        'sentiment': (396, 400)
    }

    saliency_scores = {}

    for group_name, (start_idx, end_idx) in feature_groups.items():
        group_gradients = gradients[start_idx:end_idx]
        saliency_scores[group_name] = {
            'mean_gradient': np.mean(group_gradients),
            'max_gradient': np.max(group_gradients),
            'total_gradient': np.sum(group_gradients)
        }

    return saliency_scores


def analyze_misclassifications(predictions, labels, probabilities, indices, df, top_k=20):
    """
    Analyze misclassified samples.

    Args:
        predictions (np.ndarray): Predicted labels
        labels (np.ndarray): True labels
        probabilities (np.ndarray): Prediction probabilities
        indices (np.ndarray): Sample indices in original dataframe
        df (pd.DataFrame): Original dataframe with tweet text
        top_k (int): Number of top misclassifications to return

    Returns:
        pd.DataFrame: Misclassified samples with details
    """
    # Find misclassifications
    misclassified_mask = predictions != labels

    misclassified_indices = indices[misclassified_mask]
    misclassified_true = labels[misclassified_mask]
    misclassified_pred = predictions[misclassified_mask]
    misclassified_probs = probabilities[misclassified_mask]

    # Get confidence scores (max probability)
    misclassified_confidence = np.max(misclassified_probs, axis=1)

    # Create dataframe
    misclass_df = pd.DataFrame({
        'original_index': misclassified_indices,
        'true_label': misclassified_true,
        'predicted_label': misclassified_pred,
        'confidence': misclassified_confidence,
        'prob_low': misclassified_probs[:, 0],
        'prob_moderate': misclassified_probs[:, 1],
        'prob_high': misclassified_probs[:, 2]
    })

    # Map labels to names
    label_map = {0: 'Low', 1: 'Moderate', 2: 'High'}
    misclass_df['true_label_name'] = misclass_df['true_label'].map(label_map)
    misclass_df['predicted_label_name'] = misclass_df['predicted_label'].map(label_map)

    # Add tweet text if available
    if 'tweet_text' in df.columns:
        misclass_df = misclass_df.merge(
            df[['tweet_text']].reset_index().rename(columns={'index': 'original_index'}),
            on='original_index',
            how='left'
        )

    # Sort by confidence (highest confidence errors first)
    misclass_df = misclass_df.sort_values('confidence', ascending=False)

    return misclass_df.head(top_k)


if __name__ == "__main__":
    # Test evaluation functions
    print("Testing evaluation functions...")

    from model import EarlyFusionMLP
    from dataset import MultimodalDataset, collate_multimodal
    from torch.utils.data import DataLoader

    # Create dummy data
    n_samples = 100
    embeddings = np.random.randn(n_samples, 384)
    satellite = np.random.rand(n_samples, 4)
    emotion = np.random.randint(0, 2, (n_samples, 8)).astype(np.float32)
    sentiment = np.random.randn(n_samples, 4)
    labels = np.random.randint(0, 3, n_samples)

    dataset = MultimodalDataset(embeddings, satellite, emotion, sentiment, labels)
    dataloader = DataLoader(dataset, batch_size=16, collate_fn=collate_multimodal)

    # Create model
    model = EarlyFusionMLP(input_dim=400, hidden_dims=[256, 128, 64], num_classes=3)
    device = torch.device('cpu')
    model.to(device)

    # Test evaluation
    print("\nTesting evaluate_model()...")
    results = evaluate_model(model, dataloader, device, criterion=nn.CrossEntropyLoss())
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Macro F1: {results['macro_f1']:.4f}")
    print(f"Loss: {results['loss']:.4f}")

    # Test permutation importance (quick test with 2 repeats)
    print("\nTesting permutation_importance()...")
    importance = permutation_importance(model, dataloader, device, n_repeats=2)

    print("\nFeature Importance Summary:")
    for feature, scores in importance.items():
        print(f"  {feature}: {scores['mean_f1_drop']:.4f} (relative: {scores['relative_importance']:.2%})")
