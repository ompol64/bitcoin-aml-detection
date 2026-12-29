"""
Data loader for the Elliptic Bitcoin Transaction Dataset.
Loads the dataset from PyTorch Geometric and handles train/test splits.
"""

import torch
import numpy as np
from torch_geometric.datasets import EllipticBitcoinDataset
from torch_geometric.transforms import NormalizeFeatures
from sklearn.model_selection import train_test_split
import pandas as pd


def load_elliptic_dataset(root='data/elliptic'):
    """
    Load the Elliptic Bitcoin Transaction Dataset.

    The dataset will be downloaded automatically if not present.

    Returns:
        dataset: PyG dataset object
    """
    dataset = EllipticBitcoinDataset(root=root, transform=NormalizeFeatures())
    return dataset


def get_data_summary(dataset):
    """
    Print summary statistics about the dataset.

    Args:
        dataset: PyG EllipseDataset object

    Returns:
        dict: Summary statistics
    """
    data = dataset[0]

    summary = {
        'num_nodes': data.num_nodes,
        'num_edges': data.num_edges,
        'num_features': data.num_features,
        'edge_index_shape': data.edge_index.shape,
        'x_shape': data.x.shape,
    }

    print(f"Dataset Summary:")
    print(f"  Nodes (transactions): {summary['num_nodes']:,}")
    print(f"  Edges (payments): {summary['num_edges']:,}")
    print(f"  Features per node: {summary['num_features']}")

    return summary


def get_labels(data):
    """
    Extract and analyze labels from the dataset.

    Args:
        data: PyG Data object

    Returns:
        dict: Label counts and distributions
    """
    y = data.y.numpy()

    # Labels: -1 = unknown, 0 = licit, 1 = illicit
    label_names = {-1: 'unknown', 0: 'licit', 1: 'illicit'}

    label_counts = {name: (y == label).sum() for label, name in label_names.items()}

    print(f"\nLabel Distribution:")
    for name, count in label_counts.items():
        print(f"  {name.capitalize()}: {count:,}")

    return label_counts


def temporal_train_test_split(data, train_steps=34, test_steps=49):
    """
    Split data by time steps as in the original paper.

    Time steps 1-34 for training, 35-49 for testing.
    This simulates predicting on future transactions.

    Args:
        data: PyG Data object with time_step attribute
        train_steps: Last time step for training (inclusive)
        test_steps: Last time step for dataset

    Returns:
        train_mask, test_mask: Boolean masks for train/test nodes
    """
    # Get time steps (stored in data.train_mask or needs to be computed)
    # The Elliptic dataset stores time steps in the order of nodes
    # Time steps: 1-49, with step 1 at the beginning

    num_nodes = data.num_nodes

    # Calculate nodes per time step (dataset is uniformly distributed)
    nodes_per_step = num_nodes // 49

    # Create masks based on time steps
    train_end = train_steps * nodes_per_step
    test_start = train_end

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)

    train_mask[:train_end] = True
    test_mask[test_start:] = True

    # Filter for labeled nodes only (exclude unknown labels -1)
    labeled_mask = (data.y == 0) | (data.y == 1)

    # Combine masks
    actual_train_mask = train_mask & labeled_mask
    actual_test_mask = test_mask & labeled_mask

    print(f"\nTemporal Split (Time-based):")
    print(f"  Training nodes (steps 1-{train_steps}): {actual_train_mask.sum().item():,}")
    print(f"  Testing nodes (steps {train_steps+1}-{test_steps}): {actual_test_mask.sum().item():,}")
    print(f"  Total labeled nodes: {labeled_mask.sum().item():,}")

    return actual_train_mask, actual_test_mask, labeled_mask


def get_class_weights(data, train_mask):
    """
    Calculate class weights for imbalanced data.

    Args:
        data: PyG Data object
        train_mask: Boolean mask for training nodes

    Returns:
        Tensor of class weights [weight_for_licit, weight_for_illicit]
    """
    train_y = data.y[train_mask]

    # Count classes in training set
    licit_count = (train_y == 0).sum().item()
    illicit_count = (train_y == 1).sum().item()

    # Calculate inverse frequency weights
    total = licit_count + illicit_count
    weight_licit = total / (2 * licit_count)
    weight_illicit = total / (2 * illicit_count)

    print(f"\nClass Weights:")
    print(f"  Licit weight: {weight_licit:.4f}")
    print(f"  Illicit weight: {weight_illicit:.4f}")

    return torch.tensor([weight_licit, weight_illicit], dtype=torch.float)


def plot_label_timeline(data):
    """
    Plot the distribution of illicit transactions over time steps.

    This reveals important data drift - after step 43, a major dark market
    shut down, causing model performance to drop.

    Args:
        data: PyG Data object
    """
    import matplotlib.pyplot as plt

    y = data.y.numpy()
    num_nodes = data.num_nodes
    nodes_per_step = num_nodes // 49

    # Count illicit transactions per time step
    illicit_per_step = []
    for step in range(49):
        start_idx = step * nodes_per_step
        end_idx = (step + 1) * nodes_per_step if step < 48 else num_nodes
        step_nodes = y[start_idx:end_idx]
        illicit_count = (step_nodes == 1).sum()
        illicit_per_step.append(illicit_count)

    plt.figure(figsize=(12, 6))
    plt.bar(range(1, 50), illicit_per_step, color='darkred', alpha=0.7)
    plt.axvline(x=43, color='orange', linestyle='--', label='Dark market shutdown (step 43)')
    plt.xlabel('Time Step')
    plt.ylabel('Number of Illicit Transactions')
    plt.title('Illicit Transaction Distribution Over Time')
    plt.legend()
    plt.tight_layout()
    plt.savefig('notebooks/illicit_distribution.png', dpi=150)
    plt.close()

    print("\nSaved: notebooks/illicit_distribution.png")


if __name__ == "__main__":
    # Load and explore the dataset
    dataset = load_elliptic_dataset()

    print(f"\nDataset loaded from PyTorch Geometric")
    get_data_summary(dataset)

    data = dataset[0]
    get_labels(data)

    # Split data
    train_mask, test_mask, labeled_mask = temporal_train_test_split(data)

    # Calculate class weights
    weights = get_class_weights(data, train_mask)

    # Plot timeline
    plot_label_timeline(data)

    print("\nData loading complete!")