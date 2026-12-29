"""
Baseline Random Forest classifier for the Elliptic Bitcoin Dataset.
Uses only the 165 transaction features, providing a benchmark for GNN performance.
"""

import torch
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, classification_report
import joblib
import os


def prepare_features_labels(data, train_mask, test_mask):
    """
    Extract features and labels for train/test sets.

    Args:
        data: PyG Data object
        train_mask: Boolean mask for training nodes
        test_mask: Boolean mask for testing nodes

    Returns:
        X_train, y_train, X_test, y_test, train_idx, test_idx
    """
    X = data.x.numpy()
    y = data.y.numpy()

    train_idx = train_mask.nonzero(as_tuple=True)[0]
    test_idx = test_mask.nonzero(as_tuple=True)[0]

    X_train = X[train_idx]
    y_train = y[train_idx]
    X_test = X[test_idx]
    y_test = y[test_idx]

    print(f"\nTrain set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")

    return X_train, y_train, X_test, y_test, train_idx, test_idx


def train_random_forest(X_train, y_train, n_estimators=200, max_depth=10, random_state=42):
    """
    Train a Random Forest classifier.

    Args:
        X_train: Training features
        y_train: Training labels
        n_estimators: Number of trees
        max_depth: Maximum tree depth
        random_state: Random seed

    Returns:
        Trained RandomForestClassifier
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight='balanced',  # Handle class imbalance
        random_state=random_state,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    print(f"\nRandom Forest trained with {n_estimators} trees")

    return model


def evaluate_model(model, X_test, y_test, target_name='illicit'):
    """
    Evaluate model performance using F1 score on the illicit class.

    Args:
        model: Trained classifier
        X_test: Test features
        y_test: Test labels
        target_name: Name of the illicit class (usually 1)

    Returns:
        dict: Evaluation metrics
    """
    y_pred = model.predict(X_test)

    # Calculate F1 score on illicit class (label 1)
    f1 = f1_score(y_test, y_pred, pos_label=target_name)
    precision = precision_score(y_test, y_pred, pos_label=target_name)
    recall = recall_score(y_test, y_pred, pos_label=target_name)

    metrics = {
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

    print(f"\n{'='*50}")
    print(f"Random Forest Results:")
    print(f"{'='*50}")
    print(f"F1 Score (illicit): {f1:.4f}")
    print(f"Precision (illicit): {precision:.4f}")
    print(f"Recall (illicit): {recall:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['licit', 'illicit']))

    return metrics


def save_model(model, filepath):
    """
    Save trained model to disk.

    Args:
        model: Trained model
        filepath: Path to save model
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"\nModel saved to {filepath}")


def load_model(filepath):
    """
    Load trained model from disk.

    Args:
        filepath: Path to load model from

    Returns:
        Loaded model
    """
    model = joblib.load(filepath)
    print(f"Model loaded from {filepath}")
    return model


def run_baseline(data, train_mask, test_mask, save=True):
    """
    Run the complete baseline training and evaluation pipeline.

    Args:
        data: PyG Data object
        train_mask: Boolean mask for training nodes
        test_mask: Boolean mask for testing nodes
        save: Whether to save the model

    Returns:
        model: Trained RandomForestClassifier
        metrics: Dictionary of evaluation metrics
    """
    # Prepare data
    X_train, y_train, X_test, y_test, train_idx, test_idx = \
        prepare_features_labels(data, train_mask, test_mask)

    # Train model
    model = train_random_forest(X_train, y_train)

    # Evaluate
    metrics = evaluate_model(model, X_test, y_test)

    # Save model
    if save:
        save_model(model, 'models/random_forest_baseline.pkl')

    return model, metrics, (X_test, y_test, test_idx)


if __name__ == "__main__":
    # Import data loader
    from data_loader import load_elliptic_dataset, temporal_train_test_split

    # Load data
    dataset = load_elliptic_dataset()
    data = dataset[0]

    # Split data
    train_mask, test_mask, labeled_mask = temporal_train_test_split(data)

    # Run baseline
    model, metrics, test_data = run_baseline(data, train_mask, test_mask)

    print(f"\n{'='*50}")
    print(f"Baseline F1 Score: {metrics['f1']:.4f}")
    print("This is the benchmark the GNN must beat!")
    print(f"{'='*50}")