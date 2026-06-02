"""
Smoke tests for SAGDFN model components.
"""

import torch
import sys
import os

# Add parent directory for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.sagdfn import (
    SAGDFNModel, EncoderModel, DecoderModel, ATTenModel,
    count_parameters, entmax_adj
)
from src.models.cell import DCGRUCell, LayerParams
from src.models.loss import masked_mae_loss, masked_mape_loss, masked_mse_loss
from src.models.lstm import LSTMBaseline


def test_dcgru_cell():
    """Test DCGRU cell forward pass."""
    device = torch.device('cpu')
    batch_size = 4
    num_nodes = 10
    num_units = 64
    max_diffusion_step = 2

    cell = DCGRUCell(num_units, max_diffusion_step, num_nodes, device=device)

    inputs = torch.randn(batch_size, num_nodes * 2)  # 2 input dim
    hx = torch.randn(batch_size, num_nodes * num_units)
    adj = torch.rand(num_nodes, num_nodes)
    node_index = torch.randint(0, num_nodes, (num_nodes, 5))

    output = cell(inputs, hx, adj, node_index)
    assert output.shape == (batch_size, num_nodes * num_units)
    print("[PASS] DCGRU cell forward")


def test_encoder_model():
    """Test encoder forward pass."""
    device = torch.device('cpu')
    kwargs = {
        'num_nodes': 10, 'input_dim': 2, 'seq_len': 12,
        'rnn_units': 32, 'num_rnn_layers': 2, 'max_diffusion_step': 2,
        'filter_type': 'dual_random_walk'
    }
    encoder = EncoderModel(device, **kwargs)
    inputs = torch.randn(4, 10 * 2)  # batch_size=4
    adj = torch.rand(10, 10)
    node_index = torch.randint(0, 10, (10, 5))

    output, hidden = encoder(inputs, adj, node_index)
    assert output.shape == (4, 10 * 32)
    assert hidden.shape == (2, 4, 10 * 32)  # 2 layers
    print("[PASS] Encoder forward")


def test_decoder_model():
    """Test decoder forward pass (GRU mode)."""
    device = torch.device('cpu')
    kwargs = {
        'num_nodes': 10, 'output_dim': 1, 'horizon': 12,
        'rnn_units': 32, 'num_rnn_layers': 2, 'max_diffusion_step': 2,
        'filter_type': 'dual_random_walk', 'decoder': 'GRU'
    }
    decoder = DecoderModel(device, **kwargs)
    inputs = torch.randn(4, 10 * 1)  # batch_size=4
    hidden = torch.randn(2, 4, 10 * 32)
    adj = torch.rand(10, 10)
    node_index = torch.randint(0, 10, (10, 5))

    output, hidden_out = decoder(inputs, adj, node_index, hidden)
    assert output.shape == (4, 10 * 1)
    print("[PASS] Decoder forward (GRU)")


def test_sagdfn_forward():
    """Test full SAGDFN forward pass."""
    import logging
    device = torch.device('cpu')
    logger = logging.getLogger('test')
    kwargs = {
        'num_nodes': 10, 'input_dim': 2, 'output_dim': 1,
        'seq_len': 12, 'horizon': 12, 'rnn_units': 32,
        'num_rnn_layers': 1, 'max_diffusion_step': 2,
        'filter_type': 'dual_random_walk', 'decoder': 'GRU',
        'emb_dim': 2000, 'use_curriculum_learning': False,
        'threshold': 0.5, 'cl_decay_steps': 2000
    }
    model = SAGDFNModel(logger, device=device, **kwargs)

    batch_size = 4
    inputs = torch.randn(12, batch_size, 10 * 2)  # (T, B, N*input)
    node_feas = torch.randn(10, 2000)  # (N, emb_dim) — as used in supervisor

    output, mid, adj = model(inputs, node_feas, batches_seen=0, batch_idx=0)
    assert output.shape == (12, batch_size, 10 * 1)  # (H, B, N*output)
    print(f"[PASS] SAGDFN forward, params: {count_parameters(model):,}")


def test_lstm_baseline():
    """Test LSTM baseline forward pass."""
    device = torch.device('cpu')
    model = LSTMBaseline(
        num_nodes=10, input_dim=2, output_dim=1, horizon=12,
        hidden_dim=64, num_layers=2, device=device
    )

    inputs = torch.randn(12, 4, 10 * 2)  # (T, B, N*input)
    output = model(inputs)
    assert output.shape == (12, 4, 10 * 1)
    print(f"[PASS] LSTM baseline forward")


def test_loss_functions():
    """Test masked loss functions."""
    y_pred = torch.randn(4, 12, 10, 1)
    y_true = y_pred + 0.1 * torch.randn(4, 12, 10, 1)
    y_true[:, :, 0, :] = 0  # set some to zero

    mae = masked_mae_loss(y_pred, y_true)
    mape = masked_mape_loss(y_pred, y_true)
    mse = masked_mse_loss(y_pred, y_true)

    assert mae.item() > 0
    assert mape.item() > 0
    assert mse.item() > 0
    print(f"[PASS] Loss functions: MAE={mae.item():.4f}, MAPE={mape.item():.4f}")


if __name__ == '__main__':
    test_dcgru_cell()
    test_encoder_model()
    test_decoder_model()
    test_sagdfn_forward()
    test_lstm_baseline()
    test_loss_functions()
    print("\nAll tests passed!")
