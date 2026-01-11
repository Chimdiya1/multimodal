"""
Early Fusion MLP Model Architecture.
Concatenates all modalities and learns joint representation.
"""

import torch
import torch.nn as nn


class EarlyFusionMLP(nn.Module):
    """
    Early Fusion Multilayer Perceptron for multimodal damage classification.

    Architecture:
        Input (400 dims) = Tweet Embedding (384) + Satellite (4) + Emotion (8) + Sentiment (4)
            ↓
        Hidden Layer 1: Linear(input_dim→256) + BatchNorm + ReLU + Dropout(0.3)
            ↓
        Hidden Layer 2: Linear(256→128) + BatchNorm + ReLU + Dropout(0.3)
            ↓
        Hidden Layer 3: Linear(128→64) + BatchNorm + ReLU + Dropout(0.2)
            ↓
        Output Layer: Linear(64→3) → [Low, Moderate, High] logits
    """

    def __init__(self, input_dim=400, hidden_dims=[256, 128, 64],
                 dropout_rates=[0.3, 0.3, 0.2], num_classes=3):
        """
        Initialize Early Fusion MLP.

        Args:
            input_dim (int): Total input feature dimension
            hidden_dims (list): Hidden layer dimensions
            dropout_rates (list): Dropout rates for each hidden layer
            num_classes (int): Number of output classes
        """
        super(EarlyFusionMLP, self).__init__()

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout_rates = dropout_rates
        self.num_classes = num_classes

        # Build layers dynamically
        layers = []
        prev_dim = input_dim

        for hidden_dim, dropout_rate in zip(hidden_dims, dropout_rates):
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = hidden_dim

        # Output layer (no activation, will use CrossEntropyLoss)
        layers.append(nn.Linear(prev_dim, num_classes))

        self.network = nn.Sequential(*layers)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize model weights using Xavier initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        """
        Forward pass.

        Args:
            x (torch.Tensor): Input features [batch_size, input_dim]

        Returns:
            torch.Tensor: Class logits [batch_size, num_classes]
        """
        return self.network(x)

    def get_num_parameters(self):
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_architecture_summary(self):
        """Return string summary of architecture."""
        summary = f"EarlyFusionMLP Architecture:\n"
        summary += f"  Input dimension: {self.input_dim}\n"
        summary += f"  Hidden layers: {self.hidden_dims}\n"
        summary += f"  Dropout rates: {self.dropout_rates}\n"
        summary += f"  Output classes: {self.num_classes}\n"
        summary += f"  Total parameters: {self.get_num_parameters():,}\n"
        return summary


class AblationMLP(nn.Module):
    """
    Simplified MLP for ablation experiments.
    Same architecture as EarlyFusionMLP but with configurable dimensions.
    """

    def __init__(self, input_dim, hidden_dims, dropout_rates, num_classes=3):
        """
        Initialize Ablation MLP.

        Args:
            input_dim (int): Input feature dimension
            hidden_dims (list): Hidden layer dimensions
            dropout_rates (list): Dropout rates
            num_classes (int): Number of output classes
        """
        super(AblationMLP, self).__init__()

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout_rates = dropout_rates
        self.num_classes = num_classes

        # Build layers
        layers = []
        prev_dim = input_dim

        for hidden_dim, dropout_rate in zip(hidden_dims, dropout_rates):
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, num_classes))

        self.network = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        """Initialize weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        """Forward pass."""
        return self.network(x)

    def get_num_parameters(self):
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test model instantiation
    print("Testing EarlyFusionMLP...")
    model = EarlyFusionMLP(input_dim=400, hidden_dims=[256, 128, 64],
                          dropout_rates=[0.3, 0.3, 0.2], num_classes=3)
    print(model.get_architecture_summary())

    # Test forward pass
    batch_size = 16
    dummy_input = torch.randn(batch_size, 400)
    output = model(dummy_input)
    print(f"\nTest forward pass:")
    print(f"  Input shape: {dummy_input.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Output sample: {output[0]}")

    # Test ablation model
    print("\n" + "="*80)
    print("Testing AblationMLP (embeddings only)...")
    ablation_model = AblationMLP(input_dim=384, hidden_dims=[256, 128],
                                 dropout_rates=[0.3, 0.2], num_classes=3)
    print(f"Parameters: {ablation_model.get_num_parameters():,}")

    dummy_input_ablation = torch.randn(batch_size, 384)
    output_ablation = ablation_model(dummy_input_ablation)
    print(f"Input shape: {dummy_input_ablation.shape}")
    print(f"Output shape: {output_ablation.shape}")
