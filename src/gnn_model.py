"""
Graph Neural Network for Bitcoin Money Laundering Detection.
Implements a 2-layer GCN/SAGE with class weighting.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, global_mean_pool
from torch_geometric.data import DataLoader
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, classification_report
import os


class BitcoinGNN(nn.Module):
    """
    Graph Neural Network for detecting illicit Bitcoin transactions.

    Architecture:
        - Input: 165 features per transaction
        - 2 layers of GCN convolution
        - Linear classifier with 2 outputs (licit, illicit)
    """

    def __init__(self, in_channels, hidden_channels=128, out_channels=2, dropout=0.5):
        """
        Initialize the GNN model.

        Args:
            in_channels: Number of input features (165 for Elliptic)
            hidden_channels: Number of hidden units
            out_channels: Number of output classes (2: licit, illicit)
            dropout: Dropout probability
        """
        super(BitcoinGNN, self).__init__()

        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)

        self.dropout = nn.Dropout(dropout)
        self.lin = nn.Linear(hidden_channels, out_channels)

        # Batch normalization for stability
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.bn2 = nn.BatchNorm1d(hidden_channels)

    def forward(self, x, edge_index, batch=None):
        """
        Forward pass through the GNN.

        Args:
            x: Node features [num_nodes, num_features]
            edge_index: Edge indices [2, num_edges]
            batch: Batch vector (None for single graph)

        Returns:
            out: Class logits [num_nodes, 2]
        """
        # First GCN layer
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)

        # Second GCN layer
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout(x)

        # Classification
        out = self.lin(x)

        return out


class SAGEBitcoinGNN(nn.Module):
    """
    Alternative GraphSAGE implementation.
    Uses mean aggregation instead of GCN's normalization.
    """

    def __init__(self, in_channels, hidden_channels=128, out_channels=2, dropout=0.5):
        super(SAGEBitcoinGNN, self).__init__()

        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)

        self.dropout = nn.Dropout(dropout)
        self.lin = nn.Linear(hidden_channels, out_channels)

        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.bn2 = nn.BatchNorm1d(hidden_channels)

    def forward(self, x, edge_index, batch=None):
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout(x)

        out = self.lin(x)
        return out


def weighted_f1_loss(pred, target, class_weights):
    """
    Custom loss function that incorporates class weights.

    Args:
        pred: Model predictions [num_nodes, num_classes]
        target: Ground truth labels [num_nodes]
        class_weights: Tensor of class weights

    Returns:
        loss: Weighted cross-entropy loss
    """
    weights = class_weights.to(pred.device)
    loss = F.cross_entropy(pred, target, weight=weights)
    return loss


def train_epoch(model, data, train_mask, optimizer, class_weights, device):
    """
    Train for one epoch.

    Args:
        model: GNN model
        data: PyG Data object
        train_mask: Boolean mask for training nodes
        optimizer: Optimizer
        class_weights: Tensor of class weights
        device: torch device

    Returns:
        avg_loss: Average training loss
    """
    model.train()
    optimizer.zero_grad()

    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    y = data.y.to(device)

    out = model(x, edge_index)

    # Only compute loss on training nodes
    loss = weighted_f1_loss(out[train_mask], y[train_mask], class_weights)

    loss.backward()
    optimizer.step()

    return loss.item()


def test_model(model, data, test_mask, class_weights, device):
    """
    Evaluate model on test set.

    Args:
        model: GNN model
        data: PyG Data object
        test_mask: Boolean mask for testing nodes
        class_weights: Tensor of class weights (unused but kept for consistency)
        device: torch device

    Returns:
        metrics: Dictionary of evaluation metrics
    """
    model.eval()

    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    y = data.y.to(device)

    with torch.no_grad():
        out = model(x, edge_index)
        pred = out[test_mask].argmax(dim=1)
        true = y[test_mask]

    pred_np = pred.cpu().numpy()
    true_np = true.cpu().numpy()

    f1 = f1_score(true_np, pred_np, pos_label=1)
    precision = precision_score(true_np, pred_np, pos_label=1)
    recall = recall_score(true_np, pred_np, pos_label=1)

    metrics = {
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

    return metrics, pred_np, true_np


def train_gnn(data, train_mask, test_mask, class_weights, epochs=200, lr=0.01, hidden=128):
    """
    Train the GNN model.

    Args:
        data: PyG Data object
        train_mask: Boolean mask for training nodes
        test_mask: Boolean mask for testing nodes
        class_weights: Tensor of class weights
        epochs: Number of training epochs
        lr: Learning rate
        hidden: Hidden dimension size

    Returns:
        model: Trained model
        history: Training history
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nTraining on device: {device}")

    # Initialize model - using GCN
    model = BitcoinGNN(
        in_channels=data.num_features,
        hidden_channels=hidden,
        out_channels=2,
        dropout=0.5
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=5e-4  # L2 regularization
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=50,
        gamma=0.5
    )

    history = {
        'train_loss': [],
        'test_f1': [],
        'test_precision': [],
        'test_recall': []
    }

    print(f"\nTraining for {epochs} epochs...")

    for epoch in range(epochs):
        loss = train_epoch(model, data, train_mask, optimizer, class_weights, device)
        scheduler.step()

        if (epoch + 1) % 20 == 0 or epoch == 0:
            metrics, _, _ = test_model(model, data, test_mask, class_weights, device)

            history['train_loss'].append(loss)
            history['test_f1'].append(metrics['f1'])
            history['test_precision'].append(metrics['precision'])
            history['test_recall'].append(metrics['recall'])

            print(f"Epoch {epoch+1:3d} | Loss: {loss:.4f} | F1: {metrics['f1']:.4f} | "
                  f"P: {metrics['precision']:.4f} | R: {metrics['recall']:.4f}")

    # Final evaluation
    final_metrics, pred, true = test_model(model, data, test_mask, class_weights, device)

    print(f"\n{'='*50}")
    print(f"GNN Final Results:")
    print(f"{'='*50}")
    print(f"F1 Score (illicit): {final_metrics['f1']:.4f}")
    print(f"Precision (illicit): {final_metrics['precision']:.4f}")
    print(f"Recall (illicit): {final_metrics['recall']:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(true, pred, target_names=['licit', 'illicit']))

    return model, history, final_metrics


def save_model(model, filepath):
    """Save model to disk."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save(model.state_dict(), filepath)
    print(f"\nModel saved to {filepath}")


def load_model(model, filepath, device):
    """Load model from disk."""
    model.load_state_dict(torch.load(filepath, map_location=device))
    model.eval()
    print(f"\nModel loaded from {filepath}")
    return model


def get_embeddings(model, data, device):
    """
    Extract GNN embeddings for all nodes.

    Args:
        model: Trained GNN model
        data: PyG Data object
        device: torch device

    Returns:
        embeddings: numpy array of shape [num_nodes, hidden_dim]
    """
    model.eval()

    x = data.x.to(device)
    edge_index = data.edge_index.to(device)

    with torch.no_grad():
        # Get embeddings from second layer
        h = model.conv1(x, edge_index)
        h = F.relu(h)
        h = model.dropout(h)
        embeddings = model.conv2(h, edge_index)
        embeddings = F.relu(embeddings)

    return embeddings.cpu().numpy()


if __name__ == "__main__":
    # Import data loader
    from data_loader import load_elliptic_dataset, temporal_train_test_split, get_class_weights

    # Load data
    dataset = load_elliptic_dataset()
    data = dataset[0]

    # Split data
    train_mask, test_mask, labeled_mask = temporal_train_test_split(data)

    # Calculate class weights
    class_weights = get_class_weights(data, train_mask)

    # Train GNN
    model, history, metrics = train_gnn(
        data, train_mask, test_mask, class_weights,
        epochs=200, lr=0.01, hidden=128
    )

    # Save model
    save_model(model, 'models/gcn_model.pt')

    print(f"\n{'='*50}")
    print(f"GNN F1 Score: {metrics['f1']:.4f}")
    print("This is the GNN's ability to detect illicit transactions")
    print(f"{'='*50}")