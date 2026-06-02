"""
Unified evaluation module for SAGDFN and baseline models.
Computes MAE, RMSE, MAPE across different prediction horizons.
"""

import numpy as np
import torch
from src.models.loss import masked_mae_loss, masked_mape_loss, masked_mse_loss


def evaluate_model(model, data_loader, scaler, train_feas, device, max_value=None):
    """Evaluate a trained model on a data loader.

    Args:
        model: trained PyTorch model
        data_loader: DataLoader instance
        scaler: StandardScaler for inverse transform
        train_feas: node features tensor
        device: torch device
        max_value: optional per-node max for Carpark rescaling

    Returns:
        dict with keys: mae, rmse, mape, horizon_15min, horizon_30min, horizon_60min
    """
    model.eval()
    iterator = data_loader.get_iterator()
    losses, mapes, mses = [], [], []
    l_3, m_3, r_3 = [], [], []
    l_6, m_6, r_6 = [], [], []
    l_12, m_12, r_12 = [], [], []

    with torch.no_grad():
        for x, y in iterator:
            x, y = _prepare_for_model(x, y, model, device)
            output, _, _ = model(x, train_feas)

            y_true = scaler.inverse_transform(y)
            y_pred = scaler.inverse_transform(output)

            # Optional Carpark rescaling
            if max_value is not None:
                mv = torch.Tensor(max_value).to(device)
                if mv.shape[0] == 1918:
                    y_true = y_true * mv
                    y_pred = y_pred * mv

            mapes.append(masked_mape_loss(y_pred, y_true).item())
            mses.append(masked_mse_loss(y_pred, y_true).item())
            losses.append(masked_mae_loss(y_pred, y_true).item())

            for L, M, R, step in [
                (l_3, m_3, r_3, 2), (l_6, m_6, r_6, 5), (l_12, m_12, r_12, 11)
            ]:
                L.append(masked_mae_loss(
                    y_pred[step:step + 1], y_true[step:step + 1]).item())
                M.append(masked_mape_loss(
                    y_pred[step:step + 1], y_true[step:step + 1]).item())
                R.append(masked_mse_loss(
                    y_pred[step:step + 1], y_true[step:step + 1]).item())

    return {
        'mae': np.mean(losses),
        'rmse': np.sqrt(np.mean(mses)),
        'mape': np.mean(mapes),
        'horizon_15min': {'mae': np.mean(l_3), 'rmse': np.sqrt(np.mean(r_3))},
        'horizon_30min': {'mae': np.mean(l_6), 'rmse': np.sqrt(np.mean(r_6))},
        'horizon_60min': {'mae': np.mean(l_12), 'rmse': np.sqrt(np.mean(r_12))},
    }


def _prepare_for_model(x, y, model, device):
    """Internal helper: shape raw data for model forward pass."""
    x = torch.from_numpy(x).float().to(device)
    y = torch.from_numpy(y).float().to(device)
    x = x.permute(1, 0, 2, 3)
    y = y.permute(1, 0, 2, 3)

    batch_size = x.size(1)
    seq_len = model.encoder_model.seq_len
    num_nodes = model.num_nodes
    input_dim = model.encoder_model.input_dim
    output_dim = model.decoder_model.output_dim
    horizon = model.decoder_model.horizon

    x = x.reshape(seq_len, batch_size, num_nodes * input_dim)
    y = y[..., :output_dim].reshape(horizon, batch_size, num_nodes * output_dim)
    return x, y


def format_results_table(results_dict):
    """Format evaluation results as a markdown table."""
    lines = [
        "| Model | MAE | RMSE | MAPE(%) | 15min MAE | 30min MAE | 60min MAE |",
        "|-------|-----|------|---------|-----------|-----------|-----------|",
    ]
    for name, res in results_dict.items():
        lines.append(
            f"| {name} | {res['mae']:.4f} | {res['rmse']:.4f} | "
            f"{res['mape']*100:.2f} | {res['horizon_15min']['mae']:.4f} | "
            f"{res['horizon_30min']['mae']:.4f} | {res['horizon_60min']['mae']:.4f} |"
        )
    return '\n'.join(lines)
