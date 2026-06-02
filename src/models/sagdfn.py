"""
SAGDFN: Scalable Adaptive Graph Diffusion Forecasting Network.

Core architecture:
  1. Node embedding → MLP projection → BatchNorm
  2. Significant neighbor sampling (sparse for large graphs)
  3. Multi-head sparse attention → learned adjacency
  4. Encoder: stacked DCGRU → hidden state
  5. Decoder: DCGRU + projection → multi-step forecasts
"""

import torch
import torch.nn as nn
from torch.nn import functional as F
from entmax import entmax_bisect
import numpy as np

from .cell import DCGRUCell


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def entmax_adj(x, device):
    """Sparse attention via entmax (alpha-entmax with alpha=1.3)."""
    alpha = torch.tensor(1.30, requires_grad=True, device=device)
    x = entmax_bisect(x, alpha)
    shape = x.size()
    _, k = x.data.max(-1)
    y_hard = torch.zeros(*shape, device=device)
    y_hard = y_hard.zero_().scatter_(-1, k.view(shape[:-1] + (1,)), 1.0)
    y = y_hard - x.data + x  # straight-through estimator
    return y


class Seq2SeqAttrs:
    """Shared attributes for encoder/decoder."""

    def __init__(self, **model_kwargs):
        self.max_diffusion_step = int(model_kwargs.get('max_diffusion_step', 2))
        self.cl_decay_steps = int(model_kwargs.get('cl_decay_steps', 1000))
        self.filter_type = model_kwargs.get('filter_type', 'laplacian')
        self.num_nodes = int(model_kwargs.get('num_nodes', 1))
        self.num_rnn_layers = int(model_kwargs.get('num_rnn_layers', 1))
        self.rnn_units = int(model_kwargs.get('rnn_units'))
        self.hidden_state_size = self.num_nodes * self.rnn_units
        self.threshold = model_kwargs.get('threshold', 0.5)


class EncoderModel(nn.Module, Seq2SeqAttrs):
    """Stacked DCGRU encoder."""

    def __init__(self, device, **model_kwargs):
        nn.Module.__init__(self)
        Seq2SeqAttrs.__init__(self, **model_kwargs)
        self._device = device
        self.input_dim = int(model_kwargs.get('input_dim', 1))
        self.seq_len = int(model_kwargs.get('seq_len'))
        self.dcgru_layers = nn.ModuleList([
            DCGRUCell(self.rnn_units, self.max_diffusion_step, self.num_nodes,
                      filter_type=self.filter_type, device=device)
            for _ in range(self.num_rnn_layers)
        ])

    def forward(self, inputs, adj, node_index, hidden_state=None):
        batch_size, _ = inputs.size()
        if hidden_state is None:
            hidden_state = torch.zeros(
                (self.num_rnn_layers, batch_size, self.hidden_state_size),
                device=self._device
            )
        hidden_states = []
        output = inputs
        for layer_num, dcgru_layer in enumerate(self.dcgru_layers):
            next_hidden_state = dcgru_layer(output, hidden_state[layer_num],
                                           adj, node_index)
            hidden_states.append(next_hidden_state)
            output = next_hidden_state
        return output, torch.stack(hidden_states)


class DecoderModel(nn.Module, Seq2SeqAttrs):
    """DCGRU decoder with GRU or MLP projection."""

    def __init__(self, device, **model_kwargs):
        nn.Module.__init__(self)
        Seq2SeqAttrs.__init__(self, **model_kwargs)
        self._device = device
        self.output_dim = int(model_kwargs.get('output_dim', 1))
        self.horizon = int(model_kwargs.get('horizon', 1))
        self.decoder_type = model_kwargs.get('decoder', 'GRU')
        if self.decoder_type == 'GRU':
            self.projection_layer = nn.Linear(self.rnn_units, self.output_dim)
        else:
            self.projection_layer = nn.Linear(self.rnn_units, self.horizon)
        self.dcgru_layers = nn.ModuleList([
            DCGRUCell(self.rnn_units, self.max_diffusion_step, self.num_nodes,
                      filter_type=self.filter_type, device=device)
            for _ in range(self.num_rnn_layers)
        ])

    def forward(self, inputs, adj, node_index, hidden_state=None):
        batch_size, _ = inputs.size()
        hidden_states = []
        output = inputs
        for layer_num, dcgru_layer in enumerate(self.dcgru_layers):
            next_hidden_state = dcgru_layer(output, hidden_state[layer_num],
                                           adj, node_index)
            hidden_states.append(next_hidden_state)
            output = next_hidden_state

        projected = self.projection_layer(output.view(-1, self.rnn_units))
        if self.decoder_type == 'GRU':
            output = projected.view(-1, self.num_nodes * self.output_dim)
        else:
            output = projected.view(batch_size, self.num_nodes * self.output_dim,
                                    self.horizon)
            output = output.transpose(0, 2).transpose(1, 2)
        return output, torch.stack(hidden_states)


class ATTenModel(nn.Module):
    """Single-head attention for graph structure learning."""

    def __init__(self, device, embedding_dim=100):
        super().__init__()
        self._device = device
        self.embedding_dim = embedding_dim
        self.fc_out = nn.Linear(self.embedding_dim * 2, self.embedding_dim)
        self.fc_cat = nn.Linear(self.embedding_dim, 2)
        self.fc2 = nn.Linear(2, 1)

    def forward(self, x):
        x = torch.relu(self.fc_out(x))
        x = self.fc_cat(x)
        adj = entmax_adj(x, self._device)
        adj = self.fc2(adj)
        return adj


class SAGDFNModel(nn.Module, Seq2SeqAttrs):
    """
    SAGDFN: Scalable Adaptive Graph Diffusion Forecasting Network.

    Learned sparse graph + multi-head attention for traffic flow prediction.
    """

    def __init__(self, logger, device=None, **model_kwargs):
        super().__init__()
        Seq2SeqAttrs.__init__(self, **model_kwargs)
        self._device = device if device is not None else torch.device('cpu')

        self.encoder_model = EncoderModel(self._device, **model_kwargs)
        self.decoder_model = DecoderModel(self._device, **model_kwargs)
        self.decoder_type = model_kwargs.get('decoder', 'GRU')
        self.cl_decay_steps = int(model_kwargs.get('cl_decay_steps', 1000))
        self.use_curriculum_learning = bool(
            model_kwargs.get('use_curriculum_learning', False)
        )
        self._logger = logger

        # Multi-head attention for graph learning
        self.num_heads = 4
        self.att_block = nn.ModuleList([
            ATTenModel(self._device) for _ in range(self.num_heads)
        ])
        self.att_fc = nn.Linear(self.num_heads, 1)

        # Node embedding projection
        self.embedding_dim = 100
        self.emb_dim = model_kwargs.get('emb_dim', 2000)
        self.hidden_drop = nn.Dropout(0.2)
        if self.emb_dim == 200:
            self.fc3 = nn.Linear(self.emb_dim, self.embedding_dim)
            self.fc4 = nn.Linear(2, 1)  # unused in this path, kept for weight compat
        else:
            self.fc3 = nn.Linear(self.emb_dim, 1000)
            self.fc4 = nn.Linear(1000, 500)
            self.fc5 = nn.Linear(500, self.embedding_dim)

        self.bn3 = nn.BatchNorm1d(self.embedding_dim)
        self.fc_out = nn.Linear(self.embedding_dim * 2, self.embedding_dim)
        self.fc_cat = nn.Linear(self.embedding_dim, 2)

        # Sparse graph sampling
        self.node_lib = torch.ones(self.num_nodes)
        self.neigb = 100
        self.sub = 20
        self.node_index = torch.multinomial(
            self.node_lib, self.num_nodes * self.neigb, replacement=True
        )
        self.node_index = torch.reshape(self.node_index, (self.num_nodes, self.neigb))

    def _compute_sampling_threshold(self, batches_seen):
        return self.cl_decay_steps / (
            self.cl_decay_steps + np.exp(batches_seen / self.cl_decay_steps)
        )

    def encoder(self, inputs, adj, node_index):
        encoder_hidden_state = None
        for t in range(self.encoder_model.seq_len):
            _, encoder_hidden_state = self.encoder_model(
                inputs[t], adj, node_index, encoder_hidden_state
            )
        return encoder_hidden_state

    def decoder(self, encoder_hidden_state, adj, node_index,
                labels=None, batches_seen=None):
        batch_size = encoder_hidden_state.size(1)
        go_symbol = torch.zeros(
            (batch_size, self.num_nodes * self.decoder_model.output_dim),
            device=self._device
        )
        decoder_hidden_state = encoder_hidden_state
        decoder_input = go_symbol
        outputs = []

        if self.decoder_type == 'GRU':
            for t in range(self.decoder_model.horizon):
                decoder_output, decoder_hidden_state = self.decoder_model(
                    decoder_input, adj, node_index, decoder_hidden_state
                )
                decoder_input = decoder_output
                outputs.append(decoder_output)
                if self.training and self.use_curriculum_learning:
                    c = np.random.uniform(0, 1)
                    if c < self._compute_sampling_threshold(batches_seen):
                        decoder_input = labels[t]
            return torch.stack(outputs)
        else:
            decoder_output, _ = self.decoder_model(
                decoder_input, adj, node_index, decoder_hidden_state
            )
            return decoder_output

    def filter_neigb(self, x, node_index, sub):
        senders = []
        for t in range(x.size(0)):
            senders.append(x[node_index[t, :], :])
        senders = torch.stack(senders)
        x_copy = x.clone().detach().unsqueeze(1)
        difference = (senders - x_copy) * (senders - x_copy)
        difference = torch.sum(difference, 2)
        sorted_node, indices = torch.sort(difference)
        del senders, x_copy, sorted_node, difference

        new_node_index = []
        for t in range(x.size(0)):
            new_node_index.append(node_index[t, indices[t, :-sub]])
        new_node_index = torch.stack(new_node_index)

        unique, counts = torch.unique(new_node_index, return_counts=True)
        sorted_v, indices = torch.sort(counts, descending=True)
        new_node_index = torch.gather(unique, 0, indices)[:self.neigb - sub]
        new_node_index = new_node_index.unsqueeze(0)
        sub_index = torch.randint(self.num_nodes, (1, sub))
        new_node_index = torch.cat((new_node_index, sub_index), 1).squeeze(0)
        return new_node_index

    def forward(self, inputs, node_feas, labels=None, batches_seen=None,
                batch_idx=None):
        x = node_feas.view(self.num_nodes, -1)

        # Embedding projection
        if self.emb_dim == 200:
            x = self.fc3(x)
            x = F.relu(x)
        else:
            x = self.fc3(x)
            x = F.relu(x)
            x = self.fc4(x)
            x = F.relu(x)
            x = self.fc5(x)
            x = F.relu(x)

        x = self.bn3(x)

        # Build sender-receiver pairs
        if self.num_nodes < 1600:
            receivers = torch.repeat_interleave(x, x.shape[0], axis=0)
            senders = torch.tile(x, (x.shape[0], 1))
        else:
            if batch_idx is not None and batch_idx < 100 and \
               batches_seen is not None and batches_seen < 50:
                self.node_index = self.filter_neigb(x, self.node_index, self.sub)
            else:
                self.node_index = self.node_index[0, :]
            senders_list = [x[self.node_index, :] for _ in range(x.size(0))]
            senders = torch.stack(senders_list)
            senders = torch.reshape(senders, (self.num_nodes * self.neigb, -1))
            receivers = torch.repeat_interleave(x, self.neigb, axis=0)

        x_cat = torch.cat([senders, receivers], dim=1)

        # Multi-head attention → adjacency
        adj_list = []
        if self.num_heads == 1:
            x_cat = torch.relu(self.fc_out(x_cat))
            x_cat = self.fc_cat(x_cat)
            adj = entmax_adj(x_cat, self._device)
            adj = adj[:, 0].clone().reshape(self.num_nodes, -1)
            adj_save = adj.clone().detach()
        else:
            for attention in self.att_block:
                adj = attention(x_cat)
                adj_list.append(adj)
            adj = torch.stack(adj_list, dim=1).squeeze(2)
            adj = self.att_fc(adj)
            adj_save = adj.clone().detach()
            adj = adj.clone().reshape(self.num_nodes, -1)

        # Mask self-loops for dense graphs
        if self.num_nodes < 1600:
            mask = torch.eye(self.num_nodes, self.num_nodes, dtype=torch.bool,
                           device=self._device)
            adj.masked_fill_(mask, 0)

        encoder_hidden_state = self.encoder(inputs, adj, self.node_index)
        self._logger.debug("Encoder complete, starting decoder")
        outputs = self.decoder(encoder_hidden_state, adj, self.node_index,
                              labels, batches_seen=batches_seen)

        if batches_seen == 0:
            self._logger.info(
                "Total trainable parameters {}".format(count_parameters(self))
            )
        return outputs, x_cat.softmax(-1)[:, 0].clone().reshape(
            self.num_nodes, -1), adj_save
