# Catch Bitcoin Money Laundering with AI

A graph neural network project using the Elliptic Bitcoin Transaction Dataset to detect illicit cryptocurrency transactions.

## Project Overview

This project implements an end-to-end machine learning pipeline for identifying money laundering activities in Bitcoin transactions using Graph Neural Networks (GNNs). Unlike traditional ML that analyzes transactions individually, this approach leverages the graph structure of Bitcoin transactions to identify patterns indicative of illicit activity.

## Dataset

The project uses the [Elliptic Bitcoin Transaction Dataset](https://www.kaggle.com/datasets ellipticco/elliptic-dataset) from Elliptic, a crypto-forensics company.

- **203,769 nodes** (Bitcoin transactions)
- **234,355 edges** (payment relationships)
- **165 features** per transaction (mixed physical and derived attributes)
- **Labels**: 4,545 illicit, 42,019 licit, rest unknown

### Temporal Split (as per the original paper)

- **Training**: Time steps 1-34
- **Testing**: Time steps 35-49

This temporal split simulates real-world deployment where models must predict on future transactions.

## Project Structure

```
├── requirements.txt        # Python dependencies
├── README.md              # Project documentation
├── data/                  # Data directory (auto-downloaded)
├── src/
│   ├── __init__.py
│   ├── data_loader.py     # Dataset loading and preprocessing
│   ├── baseline.py        # Random Forest baseline model
│   ├── gnn_model.py       # Graph Neural Network implementation
│   ├── model_selector.py  # Combined model with embeddings
│   ├── evaluator.py       # Evaluation metrics and analysis
│   └── trace.py           # Money trail tracing and visualization
└── notebooks/
    └── exploration.ipynb  # Initial data exploration
```

## Models

### 1. Baseline: Random Forest
A traditional ML approach using only the 165 transaction features, providing a benchmark for GNN performance.

### 2. Graph Neural Network (GCN/SAGE)
2-layer Graph Convolutional Network (or GraphSAGE) that:
- Learns from transaction neighbourhoods
- Identifies illicit patterns in payment structures
- Uses class weighting for imbalanced data
- Scores using F1 score on the illicit class

### 3. Combined: RF + GNN Embeddings
Adding GNN embeddings as features to Random Forest often beats either model individually.

## Key Insights

### Data Drift
After step 43, a major dark market shut down, causing model performance to drop. This is documented in the paper as a real challenge for AML systems.

## Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Download and preprocess data
python src/data_loader.py

# Train baseline model
python src/baseline.py

# Train GNN model
python src/gnn_model.py

# Run combined evaluation
python src/model_selector.py

# Trace money laundering chains
python src/trace.py
```

## Evaluation Metric

We use **F1 score on the illicit class** (not accuracy), as this better captures the model's ability to detect money laundering while balancing precision and recall.

## References

- [Elliptic Bitcoin Transaction Dataset (Kaggle)](https://www.kaggle.com/datasets ellipticco/elliptic-dataset)
- [Anti-Money Laundering in Bitcoin (arXiv)](https://arxiv.org/abs/...)
- [PyTorch Geometric Documentation](https://pytorch-geometric.readthedocs.io/)