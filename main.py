#!/usr/bin/env python3
"""
Main runner script for Bitcoin Money Laundering Detection Project.

This script orchestrates the complete pipeline:
1. Load and preprocess the Elliptic Bitcoin Dataset
2. Train baseline Random Forest classifier
3. Train Graph Neural Network (GCN)
4. Compare and combine models
5. Trace suspicious money trails
"""

import os
import sys
import torch
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda obj, *args, **kwargs: obj
import torch.nn.functional as F
import numpy as np
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import project modules
from src.data_loader import (
    load_elliptic_dataset,
    temporal_train_test_split,
    get_class_weights,
    get_labels,
    plot_label_timeline
)
from src.baseline import train_random_forest, evaluate_model, save_model as save_rf_model, prepare_features_labels
from src.gnn_model import (
    BitcoinGNN,
    train_gnn,
    save_model as save_gnn_model,
    get_embeddings
)
from src.model_selector import run_comparison_pipeline
from src.trace import run_tracing, find_suspicious_pattern


def main():
    """Run the complete Bitcoin AML detection pipeline."""
    print("="*70)
    print("BITCOIN MONEY LAUNDERING DETECTION WITH GRAPH NEURAL NETWORKS")
    print("="*70)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Create output directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('notebooks', exist_ok=True)

    # Load data
    print("\n" + "="*70)
    print("STEP 1: LOADING DATA")
    print("="*70)

    dataset = load_elliptic_dataset(root='data/elliptic')
    data = dataset[0]

    print(f"\nDataset loaded!")
    print(f"  Nodes: {data.num_nodes:,}")
    print(f"  Edges: {data.num_edges:,}")
    print(f"  Features: {data.num_features}")

    # Analyze labels
    label_counts = get_labels(data)

    # Plot label distribution over time (important for data drift analysis)
    print("\nGenerating label timeline plot...")
    plot_label_timeline(data)

    # Split data by time
    print("\n" + "="*70)
    print("STEP 2: TEMPORAL TRAIN/TEST SPLIT")
    print("="*70)

    train_mask, test_mask, labeled_mask = temporal_train_test_split(data)

    # Calculate class weights for imbalanced data
    class_weights = get_class_weights(data, train_mask)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    # ==========================================
    # Train GNN model first (needed for combined model)
    # ==========================================
    print("\n" + "="*70)
    print("STEP 3: TRAINING GNN MODEL")
    print("="*70)

    gnn_model, gnn_history, gnn_metrics = train_gnn(
        data, train_mask, test_mask, class_weights,
        epochs=200, lr=0.01, hidden=128
    )

    # ==========================================
    # Run comparison pipeline (Baseline, GNN, Combined)
    # ==========================================
    print("\n" + "="*70)
    print("STEP 4: MODEL COMPARISON (Baseline vs GNN vs Combined)")
    print("="*70)

    results = run_comparison_pipeline(
        data, train_mask, test_mask, class_weights, gnn_model
    )

    # ==========================================
    # Save models
    # ==========================================
    print("\n" + "="*70)
    print("STEP 5: SAVING MODELS")
    print("="*70)

    save_gnn_model(gnn_model, 'models/gcn_model.pt')

    if results and 'baseline_model' in results:
        save_rf_model(results['baseline_model'], 'models/random_forest_baseline.pkl')

    if results and 'combined_model' in results:
        save_rf_model(results['combined_model'], 'models/rf_with_embeddings.pkl')

    # ==========================================
    # Money Trail Tracing
    # ==========================================
    print("\n" + "="*70)
    print("STEP 6: MONEY TRAIL TRACING ANALYSIS")
    print("="*70)

    # Get GNN predictions (probabilities)
    gnn_model.eval()
    with torch.no_grad():
        out = gnn_model(data.x.to(device), data.edge_index.to(device))
        gnn_probs = F.softmax(out, dim=1).cpu().numpy()

    # Run tracing analysis
    tracing_results = run_tracing(
        data, gnn_probs,
        model_type='gnn',
        hop_distance=3,
        top_k=50
    )

    if tracing_results:
        print(f"\nTracing Results:")
        print(f"  Flagged transactions: {len(tracing_results['flagged_transactions'])}")
        print(f"  Traced nodes: {len(tracing_results['subgraph_nodes'])}")
        print(f"  Traced edges: {len(tracing_results['subgraph_edges'])}")
        print(f"  Illicit concentration: {tracing_results['quality_stats']['illicit_rate']:.1%}")

    # ==========================================
    # Find suspicious patterns
    # ==========================================
    print("\n" + "="*70)
    print("STEP 7: FINDING SUSPICIOUS PATTERNS")
    print("="*70)

    suspicious_chains = find_suspicious_pattern(data, gnn_probs, min_chain_length=5)

    print(f"\nFound {len(suspicious_chains)} suspicious chains")

    for i, chain in enumerate(suspicious_chains[:5], 1):
        print(f"\n  Chain {i}:")
        print(f"    Transactions: {chain['length']}")
        print(f"    Illicit nodes: {chain['illicit_count']}")
        print(f"    Path: {chain['start']} -> ... -> {chain['end']}")

    # ==========================================
    # Summary
    # ==========================================
    print("\n" + "="*70)
    print("FINAL RESULTS SUMMARY")
    print("="*70)

    if results:
        baseline_f1 = results['baseline_metrics']['f1']
        gnn_f1 = results['gnn_metrics']['f1']
        combined_f1 = results['combined_metrics']['f1']
    else:
        baseline_f1 = baseline_metrics.get('f1', 0)
        gnn_f1 = gnn_metrics.get('f1', 0)
        combined_f1 = combined_metrics.get('f1', 0)

    print(f"\nModel Performance (F1 Score on Illicit Class):")
    print(f"  Random Forest (Baseline): {baseline_f1:.4f}")
    print(f"  Graph Neural Network:      {gnn_f1:.4f}")
    print(f"  RF + GNN Embeddings:       {combined_f1:.4f}")

    best_f1 = max(baseline_f1, gnn_f1, combined_f1)
    if best_f1 == baseline_f1:
        best_model = "Random Forest"
    elif best_f1 == combined_f1:
        best_model = "RF + Embeddings"
    else:
        best_model = "GNN"

    print(f"\nBest Model: {best_model} (F1 = {best_f1:.4f})")

    print("\n" + "="*70)
    print("PROJECT COMPLETE")
    print("="*70)
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\nOutputs saved:")
    print("  models/gcn_model.pt - Trained GNN model")
    print("  models/random_forest_baseline.pkl - Baseline RF model")
    print("  models/rf_with_embeddings.pkl - Combined model")
    print("  notebooks/illicit_distribution.png - F1 score over time")
    print("  notebooks/model_comparison.png - Model comparison chart")
    print("  notebooks/chain_visualization.png - Money trail visualization")

    return {
        'baseline_f1': baseline_f1,
        'gnn_f1': gnn_f1,
        'combined_f1': combined_f1,
        'best_model': best_model
    }


if __name__ == "__main__":
    # Suppress warnings for cleaner output
    import warnings
    warnings.filterwarnings('ignore')

    results = main()