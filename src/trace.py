"""
Money trail tracing for flagged Bitcoin transactions.
Identifies and visualizes chains of illicit transactions.
"""

import torch
import torch.nn.functional as F
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from collections import deque
import joblib


def find_flagged_transactions(predictions, all_y, threshold=0.8, top_k=None):
    """
    Identify transactions most likely to be illicit based on predictions/probabilities.

    Args:
        predictions: Model predictions (probabilities or class labels)
        all_y: Ground truth labels (may contain -1 for unknown)
        threshold: Threshold for high-confidence predictions
        top_k: Top K predicted illicit transactions to return

    Returns:
        flagged_indices: Indices of flagged transactions
    """
    if len(predictions.shape) > 1:
        # Get probability of illicit class (index 1)
        probs = predictions[:, 1] if predictions.shape[1] > 1 else predictions
        predicted_classes = (probs > threshold).astype(int)
    else:
        predicted_classes = predictions

    # Find all flagged indices
    flagged_indices = np.where(predicted_classes == 1)[0]

    if top_k is not None and len(flagged_indices) > top_k:
        # Get probabilities for ranking
        if len(predictions.shape) > 1:
            probs = predictions[:, 1]
        else:
            probs = np.zeros(len(predictions))
            probs[predicted_classes == 1] = 1.0

        # Sort by probability and take top K
        sorted_indices = flagged_indices[np.argsort(probs[flagged_indices])[::-1]]
        flagged_indices = sorted_indices[:top_k]

    print(f"\nFound {len(flagged_indices)} flagged transactions")
    if top_k is not None:
        print(f"Top {top_k} most suspicious transactions selected")

    return flagged_indices


def build_subgraph(data, flagged_indices, hop_distance=3):
    """
    Build a subgraph containing flagged transactions and their neighbors.

    Args:
        data: PyG Data object
        flagged_indices: Indices of flagged/illicit transactions
        hop_distance: How many hops to include from flagged nodes

    Returns:
        subgraph_nodes: Set of node indices in the subgraph
        subgraph_edges: Edge list of the subgraph
    """
    edge_index = data.edge_index.numpy()
    num_nodes = data.num_nodes

    # Build adjacency list
    adj = {}
    for i in range(num_nodes):
        adj[i] = set()

    for src, dst in edge_index.T:
        adj[src].add(dst)
        adj[dst].add(src)  # Undirected for tracing backward

    # BFS to find neighborhood
    subgraph_nodes = set(flagged_indices)
    queue = deque([(node, 0) for node in flagged_indices])
    visited = set(flagged_indices)

    while queue:
        node, dist = queue.popleft()
        if dist >= hop_distance:
            continue
        for neighbor in adj.get(node, []):
            if neighbor not in visited:
                visited.add(neighbor)
                subgraph_nodes.add(neighbor)
                queue.append((neighbor, dist + 1))

    # Extract subgraph edges
    subgraph_edges = []
    for src, dst in edge_index.T:
        if src in subgraph_nodes and dst in subgraph_nodes:
            subgraph_edges.append((src, dst))

    return subgraph_nodes, subgraph_edges


def trace_money_laundering_chain(data, flagged_indices, hop_distance=3):
    """
    Trace and analyze money laundering chains from flagged transactions.

    Args:
        data: PyG Data object
        flagged_indices: Indices of flagged illicit transactions
        hop_distance: How far to trace from each flagged node

    Returns:
        chains: List of transaction chains
        subgraph_nodes: All nodes in traced subgraph
        subgraph_edges: Edges in the subgraph
    """
    subgraph_nodes, subgraph_edges = build_subgraph(data, flagged_indices, hop_distance)

    chains = []
    for idx in flagged_indices:
        chain = trace_from_node(data.edge_index.numpy(), idx, hop_distance)
        chains.append(chain)

    return chains, subgraph_nodes, subgraph_edges


def trace_from_node(edge_index, start_node, max_hops):
    """
    Trace transaction chain from a starting node.

    Args:
        edge_index: Edge index array
        start_node: Node to start tracing from
        max_hops: Maximum distance to trace

    Returns:
        chain: List of node indices representing the transaction chain
    """
    # Build adjacency
    adj = {}
    for src, dst in edge_index.T:
        if src not in adj:
            adj[src] = []
        if dst not in adj:
            adj[dst] = []
        adj[src].append(dst)
        adj[dst].append(src)

    chain = [start_node]
    visited = {start_node}
    queue = deque([(start_node, 0)])

    while queue:
        node, dist = queue.popleft()
        if dist >= max_hops:
            continue
        for neighbor in adj.get(node, []):
            if neighbor not in visited:
                visited.add(neighbor)
                chain.append(neighbor)
                queue.append((neighbor, dist + 1))

    return chain


def visualize_chain(data, chain, predictions, output_path='notebooks/chain_visualization.png'):
    """
    Visualize a money laundering transaction chain.

    Args:
        data: PyG Data object
        chain: List or set of node indices in the chain/subgraph
        predictions: Model predictions for all nodes
        output_path: Path to save the visualization
    """
    chain_set = set(int(n) for n in chain)
    G = nx.DiGraph()
    for node in chain_set:
        G.add_node(node)

    edge_index = data.edge_index.numpy()
    for src, dst in edge_index.T:
        s, d = int(src), int(dst)
        if s in chain_set and d in chain_set:
            G.add_edge(s, d)

    # Keep the largest weakly connected component so isolated nodes don't shrink the plot
    if G.number_of_nodes() > 0 and G.number_of_edges() > 0:
        largest_cc = max(nx.weakly_connected_components(G), key=len)
        G = G.subgraph(largest_cc).copy()

    # Cap dense subgraphs at 60 nodes so edges and labels stay readable
    if G.number_of_nodes() > 60:
        if len(predictions.shape) > 1 and predictions.shape[1] > 1:
            ranked = sorted(G.nodes(), key=lambda n: float(predictions[n, 1]), reverse=True)
        else:
            ranked = sorted(G.nodes(), key=lambda n: G.degree(n), reverse=True)
        sub = G.subgraph(ranked[:60]).copy()
        if sub.number_of_edges() > 0:
            largest_cc = max(nx.weakly_connected_components(sub), key=len)
            G = sub.subgraph(largest_cc).copy()
        else:
            G = sub

    node_list = list(G.nodes())
    if len(predictions.shape) > 1 and predictions.shape[1] > 1:
        node_colors = [float(predictions[n, 1]) for n in node_list]
        is_probs = True
    else:
        node_colors = [1.0 if predictions[n] == 1 else 0.0 for n in node_list]
        is_probs = False

    k_val = 1.6 / max(np.sqrt(max(G.number_of_nodes(), 1)), 1)
    pos = nx.spring_layout(G, k=k_val, iterations=100, seed=42)

    fig, ax = plt.subplots(figsize=(12, 8))
    node_sizes = [320 if c >= 0.5 else 150 for c in node_colors]

    nx.draw_networkx_edges(
        G, pos, ax=ax,
        arrows=True, arrowsize=12, arrowstyle='-|>',
        edge_color='#555555', alpha=0.55, width=1.1,
        min_source_margin=8, min_target_margin=10,
        connectionstyle='arc3,rad=0.05'
    )

    nodes = nx.draw_networkx_nodes(
        G, pos, ax=ax, nodelist=node_list,
        node_color=node_colors, cmap=plt.cm.Reds,
        vmin=0.0, vmax=1.0,
        node_size=node_sizes, edgecolors='#333333', linewidths=0.8, alpha=0.95
    )

    if is_probs:
        label_nodes = sorted(node_list, key=lambda n: (float(predictions[n, 1]), G.degree(n)), reverse=True)[:12]
    else:
        label_nodes = sorted(node_list, key=lambda n: G.degree(n), reverse=True)[:12]
    labels = {n: str(n) for n in label_nodes}
    if labels:
        nx.draw_networkx_labels(
            G, pos, labels, ax=ax, font_size=7.5, font_weight='bold',
            bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='none', alpha=0.75)
        )

    cbar = fig.colorbar(nodes, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label('Predicted Illicit Probability', fontsize=11)

    ax.set_title(
        f'Bitcoin AML Traced Transaction Subgraph ({G.number_of_nodes()} nodes, {G.number_of_edges()} directed edges)\n'
        'Darker red / larger nodes = higher predicted illicit risk',
        fontsize=13, pad=12
    )
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"\nChain visualization saved to: {output_path}")

    return G, pos, node_colors


def analyze_chain_quality(data, chain_predictions, ground_truth=None):
    """
    Analyze the quality of traced chains by looking at illicit node concentration.

    Args:
        data: PyG Data object
        chain_predictions: Predictions for nodes in chains
        ground_truth: Ground truth labels if available

    Returns:
        stats: Dictionary of chain quality statistics
    """
    y = data.y.numpy()

    if ground_truth is None:
        # Use predictions as proxy
        if len(chain_predictions.shape) > 1:
            predicted_illicit = (chain_predictions[:, 1] > 0.5).astype(int)
        else:
            predicted_illicit = chain_predictions
    else:
        predicted_illicit = ground_truth

    total_in_chain = len(predicted_illicit)
    illicit_in_chain = predicted_illicit.sum()
    illicit_rate = illicit_in_chain / total_in_chain if total_in_chain > 0 else 0

    stats = {
        'total_nodes': total_in_chain,
        'illicit_nodes': int(illicit_in_chain),
        'illicit_rate': illicit_rate
    }

    print(f"\nChain Quality Analysis:")
    print(f"  Total nodes in chains: {stats['total_nodes']}")
    print(f"  Illicit nodes: {stats['illicit_nodes']}")
    print(f"  Illicit rate: {stats['illicit_rate']:.2%}")

    return stats


def run_tracing(data, predictions, model_type='gnn', hop_distance=3, top_k=50):
    """
    Run the complete money trail tracing pipeline.

    Args:
        data: PyG Data object
        predictions: Model predictions (probabilities or class labels)
        model_type: 'gnn', 'rf', or 'combined'
        hop_distance: How far to trace from each flagged node
        top_k: Top K flagged transactions to analyze

    Returns:
        results: Dictionary with tracing results
    """
    print(f"\n{'='*60}")
    print(f"MONEY TRAIL TRACING ANALYSIS")
    print(f"Model type: {model_type}")
    print(f"{'='*60}")

    # Find flagged transactions
    flagged = find_flagged_transactions(predictions, data.y.numpy(), top_k=top_k)

    if len(flagged) == 0:
        print("No flagged transactions found!")
        return None

    # Trace chains
    print(f"\nTracing transaction chains...")
    chains, subgraph_nodes, subgraph_edges = trace_money_laundering_chain(
        data, flagged, hop_distance
    )

    print(f"Traced subgraph: {len(subgraph_nodes)} nodes, {len(subgraph_edges)} edges")

    # Visualize
    print(f"\nGenerating visualization...")
    G, pos, node_colors = visualize_chain(data, list(subgraph_nodes), predictions)

    # Analyze quality
    subgraph_predictions = predictions[list(subgraph_nodes)] if len(predictions.shape) > 1 else predictions
    stats = analyze_chain_quality(data, subgraph_predictions)

    # Get transaction details
    illicit_transactions = []
    for idx in list(flagged)[:10]:  # Top 10
        illicit_transactions.append({
            'transaction_id': int(idx),
            'features': data.x[idx].cpu().numpy().tolist() if hasattr(data.x, 'cpu') else data.x[idx].numpy().tolist()
        })

    results = {
        'flagged_transactions': flagged.tolist(),
        'subgraph_nodes': list(subgraph_nodes),
        'subgraph_edges': [(s, d) for s, d in subgraph_edges],
        'quality_stats': stats,
        'networkx_graph': G,
        'transaction_details': illicit_transactions
    }

    return results


def find_suspicious_pattern(data, predictions, min_chain_length=5):
    """
    Find suspicious patterns in the form of transaction chains.

    A chain is suspicious if it:
    1. Has multiple illicit transactions
    2. Shows a clear flow of funds
    3. Has relatively few intermediate licit transactions

    Args:
        data: PyG Data object
        predictions: Model predictions
        min_chain_length: Minimum number of nodes to consider a chain

    Returns:
        suspicious_chains: List of suspicious chains with details
    """
    edge_index = data.edge_index.numpy()
    y = data.y.numpy()

    # Build adjacency
    adj = {}
    for src, dst in edge_index.T:
        if src not in adj:
            adj[src] = []
        if dst not in adj:
            adj[dst] = []
        adj[src].append(dst)
        adj[dst].append(src)

    # Find paths between illicit nodes
    illicit_nodes = set(np.where(y == 1)[0])

    suspicious_chains = []

    # For each illicit node, find paths to other illicit nodes
    for source in list(illicit_nodes)[:50]:  # Limit for efficiency
        visited = {source}
        queue = deque([(source, [source])])

        while queue:
            node, path = queue.popleft()

            if len(path) >= min_chain_length and len(path) <= 10:
                # Check if ends at another illicit node
                if node != source and node in illicit_nodes:
                    suspicious_chains.append({
                        'chain': path,
                        'length': len(path),
                        'start': source,
                        'end': node,
                        'illicit_count': sum(1 for n in path if n in illicit_nodes)
                    })

            if len(path) < min_chain_length:
                for neighbor in adj.get(node, []):
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append((neighbor, path + [neighbor]))

    # Sort by illicit count and chain length
    suspicious_chains.sort(key=lambda x: (-x['illicit_count'], -x['length']))

    return suspicious_chains[:10]  # Top 10 chains


if __name__ == "__main__":
    # Import data loader and models
    from data_loader import load_elliptic_dataset, temporal_train_test_split
    from gnn_model import train_gnn, BitcoinGNN, get_embeddings
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score
    import torch

    # Load data
    dataset = load_elliptic_dataset()
    data = dataset[0]

    # Split data
    train_mask, test_mask, labeled_mask = temporal_train_test_split(data)

    # Train GNN
    from data_loader import get_class_weights
    class_weights = get_class_weights(data, train_mask)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    gnn_model = BitcoinGNN(in_channels=data.num_features, hidden_channels=128, out_channels=2).to(device)

    # Quick training for demo (fewer epochs)
    from gnn_model import train_epoch
    optimizer = torch.optim.Adam(gnn_model.parameters(), lr=0.01, weight_decay=5e-4)

    for epoch in range(100):
        loss = train_epoch(gnn_model, data, train_mask, optimizer, class_weights, device)
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1}, Loss: {loss:.4f}")

    # Get predictions
    gnn_model.eval()
    with torch.no_grad():
        out = gnn_model(data.x.to(device), data.edge_index.to(device))
        gnn_probs = F.softmax(out, dim=1).cpu().numpy()

    # Run tracing analysis
    results = run_tracing(data, gnn_probs, model_type='gnn', hop_distance=3, top_k=50)

    if results:
        print(f"\n{'='*60}")
        print("TRACING COMPLETE")
        print(f"{'='*60}")
        print(f"Identified {len(results['flagged_transactions'])} flagged transactions")
        print(f"Traced subgraph with {results['subgraph_nodes'].__len__()} nodes")

    print("\nSave the results to notebooks directory")