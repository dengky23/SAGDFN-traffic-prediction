"""
LSTM baseline model for traffic flow forecasting.
Implements a standard encoder-decoder LSTM seq2seq model for comparison
with the SAGDFN graph-based approach.
"""

import torch
import torch.nn as nn
import numpy as np


class LSTMBaseline(nn.Module):
    """
    Encoder-decoder LSTM for multivariate time series forecasting.

    Encoder: stacked LSTM processing input sequence.
    Decoder: LSTM with linear projection for multi-step forecasting.
    """

    def __init__(self, num_nodes, input_dim, output_dim, horizon,
                 hidden_dim=128, num_layers=2, dropout=0.0, device=None):
        """
        Args:
            num_nodes: number of traffic sensors / nodes
            input_dim: number of input features per node
            output_dim: number of output features per node
            horizon: prediction horizon (number of future steps)
            hidden_dim: LSTM hidden state dimension
            num_layers: number of LSTM layers
            dropout: dropout rate between LSTM layers
            device: torch device
        """
        super().__init__()
        self._device = device if device is not None else torch.device('cpu')
        self.num_nodes = num_nodes
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.horizon = horizon
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        input_size = num_nodes * input_dim
        output_size = num_nodes * output_dim

        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=False,
        )

        self.decoder = nn.LSTM(
            input_size=output_size,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=False,
        )

        self.projection = nn.Linear(hidden_dim, output_size)

    def forward(self, inputs, labels=None, batches_seen=None):
        """
        Args:
            inputs: (seq_len, batch_size, num_nodes * input_dim)
            labels: (horizon, batch_size, num_nodes * output_dim) [optional]
            batches_seen: not used, for API compatibility

        Returns:
            outputs: (horizon, batch_size, num_nodes * output_dim)
        """
        seq_len, batch_size, _ = inputs.shape

        # Encode
        _, (hidden, cell) = self.encoder(inputs)

        # Decode step by step
        decoder_input = torch.zeros(
            (1, batch_size, self.num_nodes * self.output_dim),
            device=self._device
        )
        outputs = []

        for t in range(self.horizon):
            decoder_output, (hidden, cell) = self.decoder(
                decoder_input, (hidden, cell)
            )
            pred = self.projection(decoder_output)
            outputs.append(pred)
            # Teacher forcing during training
            if self.training and labels is not None:
                decoder_input = labels[t:t + 1]
            else:
                decoder_input = pred

        return torch.cat(outputs, dim=0)


def train_lstm_baseline(model, data_loader, scaler, train_feas, device,
                        epochs=100, lr=0.001, max_grad_norm=5.0,
                        val_loader=None, patience=20):
    """
    Quick training loop for LSTM baseline.

    Returns:
        trained model, training losses list
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=10, factor=0.5
    )
    criterion = nn.L1Loss()

    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    best_state = None
    wait = 0

    for epoch in range(epochs):
        model.train()
        epoch_losses = []

        for x, y in data_loader.get_iterator():
            x = torch.from_numpy(x).float().permute(1, 0, 2, 3).to(device)
            y = torch.from_numpy(y).float().permute(1, 0, 2, 3).to(device)

            batch_size = x.size(1)
            x = x.reshape(x.size(0), batch_size, -1)
            y = y[..., :1].reshape(y.size(0), batch_size, -1)

            optimizer.zero_grad()
            output = model(x, y)
            loss = criterion(output, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            epoch_losses.append(loss.item())

        avg_loss = np.mean(epoch_losses)
        train_losses.append(avg_loss)

        if val_loader is not None:
            model.eval()
            val_epoch_losses = []
            with torch.no_grad():
                for x, y in val_loader.get_iterator():
                    x = torch.from_numpy(x).float().permute(1, 0, 2, 3).to(device)
                    y = torch.from_numpy(y).float().permute(1, 0, 2, 3).to(device)
                    batch_size = x.size(1)
                    x = x.reshape(x.size(0), batch_size, -1)
                    y = y[..., :1].reshape(y.size(0), batch_size, -1)
                    output = model(x)
                    val_epoch_losses.append(criterion(output, y).item())
            val_loss = np.mean(val_epoch_losses)
            val_losses.append(val_loss)
            scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

            if epoch % 10 == 0:
                print(f"Epoch {epoch}: train_loss={avg_loss:.4f}, val_loss={val_loss:.4f}")
        else:
            if epoch % 10 == 0:
                print(f"Epoch {epoch}: train_loss={avg_loss:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, train_losses, val_losses
