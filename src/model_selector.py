"""
Combined model evaluation: Random Forest with GNN embeddings.
Demonstrates that combining traditional and graph features often beats both individually.
"""

import torch
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, classification_report
import joblib
import matplotlib.pyplot as plt
import os


def get_gnn_embeddings(model, data, device):
    """
    Extract GNN embeddings for node classification.

    Args:
        model: Trained GNN model (BitcoinGNN)
        data: PyG Data object
        device: torch device

    Returns:
        embeddings: numpy array [num_nodes, hidden_dim]
    """
    model.eval()

    x = data.x.to(device)
    edge_index = data.edge_index.to(device)

    with torch.no_grad():
        # Forward through GCN layers to get embeddings
        # conv1 -> bn1 -> relu -> dropout -> conv2 -> bn2 -> relu = embeddings
        h = model.conv1(x, edge_index)
        h = model.bn1(h)
        h = torch.relu(h)
        h = model.dropout(h)
        embeddings = model.conv2(h, edge_index)
        embeddings = model.bn2(embeddings)
        embeddings = torch.relu(embeddings)

    return embeddings.cpu().numpy()


def combine_features(original_features, embeddings):
    """
    Combine original features with GNN embeddings.

    Args:
        original_features: numpy array [num_nodes, 165]
        embeddings: numpy array [num_nodes, hidden_dim]

    Returns:
        combined: numpy array with concatenated features
    """
    return np.concatenate([original_features, embeddings], axis=1)


def train_combined_model(X_train, y_train, X_test, y_test, n_estimators=300):
    """
    Train Random Forest on combined features.

    Args:
        X_train: Training features (original + embeddings)
        y_train: Training labels
        X_test: Test features
        y_test: Test labels
        n_estimators: Number of trees

    Returns:
        model: Trained RandomForestClassifier
        metrics: Dictionary of metrics
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=15,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    f1 = f1_score(y_test, y_pred, pos_label=1)
    precision = precision_score(y_test, y_pred, pos_label=1)
    recall = recall_score(y_test, y_pred, pos_label=1)

    metrics = {
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

    return model, metrics, y_pred


def compare_models(baseline_metrics, gnn_metrics, combined_metrics):
    """
    Compare performance of all three models.

    Args:
        baseline_metrics: Random Forest on original features
        gnn_metrics: GNN-only performance
        combined_metrics: RF with embeddings
    """
    print(f"\n{'='*60}")
    print(f"MODEL COMPARISON (F1 Score on Illicit Class)")
    print(f"{'='*60}")

    print(f"\n{'Model':<30} {'F1':>10} {'Precision':>12} {'Recall':>10}")
    print(f"{'-'*60}")
    print(f"{'Random Forest (Baseline)':<30} {baseline_metrics['f1']:>10.4f} "
          f"{baseline_metrics['precision']:>12.4f} {baseline_metrics['recall']:>10.4f}")

    # Need to extract from GNN metrics if it's a tuple
    if isinstance(gnn_metrics, tuple):
        gnn_metrics = gnn_metrics[0] if isinstance(gnn_metrics[0], dict) else gnn_metrics
    print(f"{'Graph Neural Network':<30} {gnn_metrics['f1']:>10.4f} "
          f"{gnn_metrics['precision']:>12.4f} {gnn_metrics['recall']:>10.4f}")
    print(f"{'RF + GNN Embeddings (Combined)':<30} {combined_metrics['f1']:>10.4f} "
          f"{combined_metrics['precision']:>12.4f} {combined_metrics['recall']:>10.4f}")

    print(f"\n{'='*60}")

    # Determine winner
    best_model = max(
        ('Random Forest', baseline_metrics['f1']),
        ('GNN', gnn_metrics['f1'] if isinstance(gnn_metrics, dict) else gnn_metrics['f1']),
        ('Combined RF+Embeddings', combined_metrics['f1'])
    )
    print(f"Best performing model: {best_model[0]} with F1 = {best_model[1]:.4f}")
    print(f"{'='*60}")


def plot_model_comparison(baseline_f1, gnn_f1, combined_f1):
    """
    Create a bar chart comparing model performance.

    Args:
        baseline_f1: Baseline F1 score
        gnn_f1: GNN F1 score
        combined_f1: Combined model F1 score
    """
    models = ['Random Forest', 'GNN', 'RF + Embeddings']
    f1_scores = [baseline_f1, gnn_f1, combined_f1]

    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, f1_scores, color=['#3498db', '#e74c3c', '#2ecc71'], alpha=0.8)

    for bar, score in zip(bars, f1_scores):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{score:.4f}', ha='center', va='bottom', fontsize=12, fontweight='bold')

    plt.xlabel('Model', fontsize=12)
    plt.ylabel('F1 Score (Illicit Class)', fontsize=12)
    plt.title('Bitcoin AML Detection: Model Performance Comparison', fontsize=14)
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig('notebooks/model_comparison.png', dpi=150)
    plt.close()

    print("\nSaved: notebooks/model_comparison.png")


def run_comparison_pipeline(data, train_mask, test_mask, class_weights, gnn_model):
    """
    Run the complete comparison pipeline.

    Args:
        data: PyG Data object
        train_mask: Boolean mask for training nodes
        test_mask: Boolean mask for testing nodes
        class_weights: Tensor of class weights
        gnn_model: Trained GNN model

    Returns:
        results: Dictionary with all metrics
    """
    X = data.x.numpy()
    y = data.y.numpy()

    train_idx = train_mask.nonzero(as_tuple=True)[0]
    test_idx = test_mask.nonzero(as_tuple=True)[0]

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1. Baseline: Random Forest on original features
    print("\n" + "="*60)
    print("1. TRAINING BASELINE (Random Forest on original features)")
    print("="*60)

    baseline_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )

    baseline_model.fit(X_train, y_train)
    baseline_pred = baseline_model.predict(X_test)
    baseline_metrics = {
        'f1': f1_score(y_test, baseline_pred, pos_label=1),
        'precision': precision_score(y_test, baseline_pred, pos_label=1),
        'recall': recall_score(y_test, baseline_pred, pos_label=1)
    }

    print(f"Baseline F1: {baseline_metrics['f1']:.4f}")

    # 2. GNN Evaluation
    print("\n" + "="*60)
    print("2. EVALUATING GRAPH NEURAL NETWORK")
    print("="*60)

    gnn_model.eval()
    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    y = data.y.to(device)

    with torch.no_grad():
        out = gnn_model(x, edge_index)
        gnn_pred = out[test_idx].argmax(dim=1).cpu().numpy()

    gnn_metrics = {
        'f1': f1_score(y[test_idx].cpu().numpy(), gnn_pred, pos_label=1),
        'precision': precision_score(y[test_idx].cpu().numpy(), gnn_pred, pos_label=1),
        'recall': recall_score(y[test_idx].cpu().numpy(), gnn_pred, pos_label=1)
    }

    print(f"GNN F1: {gnn_metrics['f1']:.4f}")

    # 3. Combined: RF with GNN embeddings
    print("\n" + "="*60)
    print("3. TRAINING COMBINED MODEL (RF + GNN Embeddings)")
    print("="*60)

    embeddings = get_gnn_embeddings(gnn_model, data, device)

    X_train_combined = combine_features(X_train, embeddings[train_idx])
    X_test_combined = combine_features(X_test, embeddings[test_idx])

    combined_model, combined_metrics, combined_pred = train_combined_model(
        X_train_combined, y_train, X_test_combined, y_test
    )

    print(f"Combined F1: {combined_metrics['f1']:.4f}")

    # 4. Comparison
    compare_models(baseline_metrics, gnn_metrics, combined_metrics)

    # 5. Visualization
    plot_model_comparison(
        baseline_metrics['f1'],
        gnn_metrics['f1'],
        combined_metrics['f1']
    )

    results = {
        'baseline_model': baseline_model,
        'combined_model': combined_model,
        'baseline_metrics': baseline_metrics,
        'gnn_metrics': gnn_metrics,
        'combined_metrics': combined_metrics,
        'predictions': {
            'baseline': baseline_pred,
            'gnn': gnn_pred,
            'combined': combined_pred
        }
    }

    return results


if __name__ == "__main__":
    # Import data loader and model
    from data_loader import load_elliptic_dataset, temporal_train_test_split, get_class_weights
    from gnn_model import train_gnn, BitcoinGNN

    # Load data
    dataset = load_elliptic_dataset()
    data = dataset[0]

    # Split data
    train_mask, test_mask, labeled_mask = temporal_train_test_split(data)
    class_weights = get_class_weights(data, train_mask)

    # Train GNN first
    gnn_model, gnn_history, gnn_metrics = train_gnn(
        data, train_mask, test_mask, class_weights,
        epochs=200, lr=0.01, hidden=128
    )

    # Run comparison
    results = run_comparison_pipeline(
        data, train_mask, test_mask, class_weights, gnn_model
    )

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    best_f1 = max(
        results['baseline_metrics']['f1'],
        results['gnn_metrics']['f1'],
        results['combined_metrics']['f1'],
    )
    print(f"Best F1 Score: {best_f1:.4f}")

    print("\nAll models and comparison chart saved!")
