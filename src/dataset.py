"""
PyTorch Dataset for multimodal fusion.
Handles loading and batching of cached features.
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class MultimodalDataset(Dataset):
    """
    PyTorch Dataset for multimodal fusion experiments.

    Loads cached features from .npy files and provides batching.
    """

    def __init__(self, embeddings, satellite, emotion, sentiment, labels, indices=None):
        """
        Initialize dataset.

        Args:
            embeddings (np.ndarray): Tweet embeddings [N, 384]
            satellite (np.ndarray): Satellite damage features [N, 4]
            emotion (np.ndarray): One-hot emotion vectors [N, 8]
            sentiment (np.ndarray): Sentiment scores [N, 4]
            labels (np.ndarray): Damage severity labels [N]
            indices (np.ndarray): Sample indices (optional)
        """
        self.embeddings = torch.FloatTensor(embeddings)
        self.satellite = torch.FloatTensor(satellite)
        self.emotion = torch.FloatTensor(emotion)
        self.sentiment = torch.FloatTensor(sentiment)
        self.labels = torch.LongTensor(labels)

        if indices is not None:
            self.indices = indices
        else:
            self.indices = np.arange(len(labels))

        # Validate dimensions
        assert len(self.embeddings) == len(self.satellite) == len(self.emotion) == len(self.sentiment) == len(self.labels), \
            "All feature arrays must have the same number of samples"

    def __len__(self):
        """Return number of samples."""
        return len(self.labels)

    def __getitem__(self, idx):
        """
        Get a single sample.

        Args:
            idx (int): Sample index

        Returns:
            dict: Dictionary containing all features and label
        """
        return {
            'embeddings': self.embeddings[idx],
            'satellite': self.satellite[idx],
            'emotion': self.emotion[idx],
            'sentiment': self.sentiment[idx],
            'label': self.labels[idx],
            'index': self.indices[idx]
        }

    def get_full_features(self):
        """
        Return concatenated features for full fusion.

        Returns:
            torch.Tensor: Concatenated features [N, 400]
        """
        return torch.cat([
            self.embeddings,
            self.satellite,
            self.emotion,
            self.sentiment
        ], dim=1)

    def get_feature_subset(self, modalities):
        """
        Return subset of features based on modalities.

        Args:
            modalities (list): List of modality names
                Options: 'embeddings', 'satellite', 'emotion', 'sentiment'

        Returns:
            torch.Tensor: Concatenated selected features
        """
        features = []

        if 'embeddings' in modalities:
            features.append(self.embeddings)
        if 'satellite' in modalities:
            features.append(self.satellite)
        if 'emotion' in modalities:
            features.append(self.emotion)
        if 'sentiment' in modalities:
            features.append(self.sentiment)

        if not features:
            raise ValueError("At least one modality must be selected")

        return torch.cat(features, dim=1)


class AblationDataset(Dataset):
    """
    Dataset for ablation experiments with specific feature subsets.
    """

    def __init__(self, features, labels, indices=None):
        """
        Initialize ablation dataset.

        Args:
            features (np.ndarray or torch.Tensor): Feature array [N, feature_dim]
            labels (np.ndarray or torch.Tensor): Labels [N]
            indices (np.ndarray): Sample indices
        """
        if isinstance(features, np.ndarray):
            self.features = torch.FloatTensor(features)
        else:
            self.features = features

        if isinstance(labels, np.ndarray):
            self.labels = torch.LongTensor(labels)
        else:
            self.labels = labels

        if indices is not None:
            self.indices = indices
        else:
            self.indices = np.arange(len(labels))

        assert len(self.features) == len(self.labels), \
            "Features and labels must have the same number of samples"

    def __len__(self):
        """Return number of samples."""
        return len(self.labels)

    def __getitem__(self, idx):
        """
        Get a single sample.

        Args:
            idx (int): Sample index

        Returns:
            tuple: (features, label, index)
        """
        return self.features[idx], self.labels[idx], self.indices[idx]


def collate_multimodal(batch):
    """
    Custom collate function for MultimodalDataset.

    Args:
        batch (list): List of sample dictionaries

    Returns:
        dict: Batched tensors
    """
    embeddings = torch.stack([item['embeddings'] for item in batch])
    satellite = torch.stack([item['satellite'] for item in batch])
    emotion = torch.stack([item['emotion'] for item in batch])
    sentiment = torch.stack([item['sentiment'] for item in batch])
    labels = torch.stack([item['label'] for item in batch])
    indices = np.array([item['index'] for item in batch])

    # Concatenate all features for full fusion
    full_features = torch.cat([embeddings, satellite, emotion, sentiment], dim=1)

    return {
        'features': full_features,
        'embeddings': embeddings,
        'satellite': satellite,
        'emotion': emotion,
        'sentiment': sentiment,
        'labels': labels,
        'indices': indices
    }


def collate_ablation(batch):
    """
    Custom collate function for AblationDataset.

    Args:
        batch (list): List of (features, label, index) tuples

    Returns:
        tuple: (batched_features, batched_labels, batched_indices)
    """
    features = torch.stack([item[0] for item in batch])
    labels = torch.stack([item[1] for item in batch])
    indices = np.array([item[2] for item in batch])

    return features, labels, indices


if __name__ == "__main__":
    # Test dataset creation
    print("Testing MultimodalDataset...")

    # Create dummy data
    n_samples = 100
    embeddings = np.random.randn(n_samples, 384)
    satellite = np.random.rand(n_samples, 4)
    emotion = np.random.randint(0, 2, (n_samples, 8)).astype(np.float32)
    sentiment = np.random.randn(n_samples, 4)
    labels = np.random.randint(0, 3, n_samples)

    # Create dataset
    dataset = MultimodalDataset(embeddings, satellite, emotion, sentiment, labels)

    print(f"Dataset size: {len(dataset)}")
    print(f"Sample 0: {dataset[0].keys()}")
    print(f"Full features shape: {dataset.get_full_features().shape}")

    # Test subset selection
    subset = dataset.get_feature_subset(['embeddings', 'satellite'])
    print(f"Embeddings + Satellite subset shape: {subset.shape}")

    # Test DataLoader
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=16, shuffle=True,
                       collate_fn=collate_multimodal)

    batch = next(iter(loader))
    print(f"\nBatch features shape: {batch['features'].shape}")
    print(f"Batch labels shape: {batch['labels'].shape}")

    print("\nTesting AblationDataset...")
    ablation_features = np.random.randn(n_samples, 384)
    ablation_dataset = AblationDataset(ablation_features, labels)

    ablation_loader = DataLoader(ablation_dataset, batch_size=16, shuffle=True,
                                collate_fn=collate_ablation)

    features_batch, labels_batch, indices_batch = next(iter(ablation_loader))
    print(f"Ablation batch features shape: {features_batch.shape}")
    print(f"Ablation batch labels shape: {labels_batch.shape}")
