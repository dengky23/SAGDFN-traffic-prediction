"""
Data loading and preprocessing for traffic flow datasets.
"""

import numpy as np
import pandas as pd
import os
import torch
from sklearn.neighbors import kneighbors_graph
from src.utils import load_dataset, StandardScaler


def load_traffic_data(data_kwargs, model_kwargs, train_kwargs, device):
    """Load dataset and prepare features for SAGDFN training.

    Returns:
        data_dict: train/val/test loaders and scaler
        train_feas: node features tensor (num_nodes, emb_dim)
        max_value: per-node max values for loss scaling
    """
    dataset_dir = data_kwargs.get('dataset_dir', 'data/METR-LA')
    batch_size = data_kwargs.get('batch_size', 64)
    test_batch_size = data_kwargs.get('test_batch_size', batch_size)
    emb_dim = model_kwargs.get('emb_dim', 2000)
    knn_k = train_kwargs.get('knn_k', 10)

    # Load .npz data
    data = load_dataset(dataset_dir, batch_size, test_batch_size)

    # Determine HDF5 source
    h5_mapping = {
        'data/METR-LA': './data/metr-la.h5',
        'data/PEMS-BAY': './data/pems-bay.h5',
        'data/CARPARK': './data/carpark_05_06.h5',
        'data/PEMS07': './data/pems07_adj.h5',
    }
    h5_path = h5_mapping.get(dataset_dir, './data/carpark_05_06.h5')
    df = pd.read_hdf(h5_path)

    num_samples = df.shape[1]
    max_value = df.iloc[:, :].max().values.astype(np.float32)

    # Generate random node features (same approach as original)
    node_feas = np.random.rand(num_samples, emb_dim).astype(np.float32)
    scaler = StandardScaler(mean=node_feas.mean(), std=node_feas.std())
    train_feas = torch.Tensor(scaler.transform(node_feas)).to(device)

    # Build KNN graph for initialization
    g = kneighbors_graph(train_feas.cpu().numpy().T, knn_k, metric='cosine')
    g = np.array(g.todense(), dtype=np.float32)

    return data, train_feas, max_value, g


def prepare_data(x, y, seq_len, num_nodes, input_dim, output_dim, horizon, device):
    """Convert raw batch to model input format.

    Args:
        x: (batch, seq_len, num_nodes, input_dim)
        y: (batch, horizon, num_nodes, input_dim)

    Returns:
        x: (seq_len, batch, num_nodes * input_dim)
        y: (horizon, batch, num_nodes * output_dim)
    """
    x = torch.from_numpy(x).float().to(device)
    y = torch.from_numpy(y).float().to(device)
    x = x.permute(1, 0, 2, 3)
    y = y.permute(1, 0, 2, 3)

    batch_size = x.size(1)
    x = x.reshape(seq_len, batch_size, num_nodes * input_dim)
    y = y[..., :output_dim].reshape(horizon, batch_size, num_nodes * output_dim)
    return x, y
