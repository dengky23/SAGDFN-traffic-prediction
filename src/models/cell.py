"""
DCGRU Cell: Diffusion Convolutional Gated Recurrent Unit.
Reference: DCRNN (Li et al., ICLR 2018)
"""

import torch
import torch.nn as nn


class LayerParams:
    """Lazy parameter registration for DCGRU cell."""

    def __init__(self, rnn_network: nn.Module, layer_type: str, device: torch.device):
        self._rnn_network = rnn_network
        self._params_dict = {}
        self._biases_dict = {}
        self._type = layer_type
        self._device = device

    def get_weights(self, shape):
        if shape not in self._params_dict:
            nn_param = nn.Parameter(torch.empty(*shape, device=self._device))
            nn.init.xavier_normal_(nn_param)
            self._params_dict[shape] = nn_param
            self._rnn_network.register_parameter(
                '{}_weight_{}'.format(self._type, str(shape)), nn_param
            )
        return self._params_dict[shape]

    def get_biases(self, length, bias_start=0.0):
        if length not in self._biases_dict:
            biases = nn.Parameter(torch.empty(length, device=self._device))
            nn.init.constant_(biases, bias_start)
            self._biases_dict[length] = biases
            self._rnn_network.register_parameter(
                '{}_biases_{}'.format(self._type, str(length)), biases
            )
        return self._biases_dict[length]


class DCGRUCell(nn.Module):
    """
    Diffusion Convolutional GRU Cell.
    Replaces the standard matrix multiplications in GRU with graph
    diffusion convolution over a learned adjacency matrix.
    """

    def __init__(self, num_units, max_diffusion_step, num_nodes,
                 nonlinearity='tanh', filter_type="laplacian",
                 use_gc_for_ru=True, device=None):
        super().__init__()
        self._device = device if device is not None else torch.device('cpu')
        self._activation = torch.tanh if nonlinearity == 'tanh' else torch.relu
        self._num_nodes = num_nodes
        self._num_units = num_units
        self._max_diffusion_step = max_diffusion_step
        self._use_gc_for_ru = use_gc_for_ru
        self._fc_params = LayerParams(self, 'fc', self._device)
        self._gconv_params = LayerParams(self, 'gconv', self._device)

    @staticmethod
    def _build_sparse_matrix(L):
        L = L.tocoo()
        indices = torch.tensor([L.row, L.col], dtype=torch.long)
        values = torch.tensor(L.data, dtype=torch.float32)
        return torch.sparse_coo_tensor(indices, values, L.shape)

    def _calculate_random_walk_matrix(self, adj_mx):
        d = torch.sum(adj_mx, 1) + 1
        d_inv = 1. / d
        d_inv = torch.where(torch.isinf(d_inv), torch.zeros_like(d_inv), d_inv)
        d_mat_inv = torch.diag(d_inv)
        random_walk_mx = torch.mm(d_mat_inv, adj_mx)
        return random_walk_mx, d_mat_inv

    def _calculate_random_walk_matrix_full(self, adj_mx):
        adj_mx = adj_mx + torch.eye(int(adj_mx.shape[0]), device=self._device)
        d = torch.sum(adj_mx, 1)
        d_inv = 1. / d
        d_inv = torch.where(torch.isinf(d_inv), torch.zeros_like(d_inv), d_inv)
        d_mat_inv = torch.diag(d_inv)
        random_walk_mx = torch.mm(d_mat_inv, adj_mx)
        return random_walk_mx

    def _message_passing(self, adj_mx, d_mat_inv, inputs, node_index):
        output = torch.mm(adj_mx, inputs[node_index, :]) + torch.mm(d_mat_inv, inputs)
        return output

    def forward(self, inputs, hx, adj, node_index):
        """
        :param inputs:  (B, num_nodes * input_dim)
        :param hx:      (B, num_nodes * rnn_units)
        :param adj:     learned adjacency matrix
        :param node_index: neighbor indices for sparse graphs
        :return:        (B, num_nodes * rnn_units)
        """
        if adj.shape[0] == adj.shape[1]:
            adj_mx = self._calculate_random_walk_matrix_full(adj).t()
            d_mat_inv = torch.eye(adj_mx.shape[0], device=self._device)
        else:
            adj_mx, d_mat_inv = self._calculate_random_walk_matrix(adj)

        output_size = 2 * self._num_units
        fn = self._gconv if self._use_gc_for_ru else self._fc

        value = torch.sigmoid(
            fn(inputs, adj_mx, node_index, d_mat_inv, hx, output_size, bias_start=1.0)
        )
        value = torch.reshape(value, (-1, self._num_nodes, output_size))
        r, u = torch.split(tensor=value, split_size_or_sections=self._num_units, dim=-1)
        r = torch.reshape(r, (-1, self._num_nodes * self._num_units))
        u = torch.reshape(u, (-1, self._num_nodes * self._num_units))

        c = self._gconv(inputs, adj_mx, node_index, d_mat_inv, r * hx, self._num_units)
        if self._activation is not None:
            c = self._activation(c)

        new_state = u * hx + (1.0 - u) * c
        return new_state

    @staticmethod
    def _concat(x, x_):
        x_ = x_.unsqueeze(0)
        return torch.cat([x, x_], dim=0)

    def _fc(self, inputs, state, output_size, bias_start=0.0):
        batch_size = inputs.shape[0]
        inputs = torch.reshape(inputs, (batch_size * self._num_nodes, -1))
        state = torch.reshape(state, (batch_size * self._num_nodes, -1))
        inputs_and_state = torch.cat([inputs, state], dim=-1)
        input_size = inputs_and_state.shape[-1]
        weights = self._fc_params.get_weights((input_size, output_size))
        value = torch.sigmoid(torch.matmul(inputs_and_state, weights))
        biases = self._fc_params.get_biases(output_size, bias_start)
        value += biases
        return value

    def _gconv(self, inputs, adj_mx, node_index, d_mat_inv, state,
               output_size, bias_start=0.0):
        batch_size = inputs.shape[0]
        inputs = torch.reshape(inputs, (batch_size, self._num_nodes, -1))
        state = torch.reshape(state, (batch_size, self._num_nodes, -1))
        inputs_and_state = torch.cat([inputs, state], dim=2)
        input_size = inputs_and_state.size(2)

        x = inputs_and_state
        x0 = x.permute(1, 2, 0)
        x0 = torch.reshape(x0, [self._num_nodes, input_size * batch_size])
        x = torch.unsqueeze(x0, 0)

        if self._max_diffusion_step == 0:
            pass
        else:
            if adj_mx.shape[0] == adj_mx.shape[1]:
                x1 = torch.mm(adj_mx, x0)
            else:
                x1 = self._message_passing(adj_mx, d_mat_inv, x0, node_index)
            x = self._concat(x, x1)

            for k in range(2, self._max_diffusion_step + 1):
                if adj_mx.shape[0] == adj_mx.shape[1]:
                    x2 = 2 * torch.mm(adj_mx, x1) - x0
                else:
                    x2 = 2 * self._message_passing(adj_mx, d_mat_inv, x1, node_index) - x0
                x = self._concat(x, x2)
                x1, x0 = x2, x1

        num_matrices = self._max_diffusion_step + 1
        x = torch.reshape(x, [num_matrices, self._num_nodes, input_size, batch_size])
        x = x.permute(3, 1, 2, 0)
        x = torch.reshape(x, [batch_size * self._num_nodes, input_size * num_matrices])

        weights = self._gconv_params.get_weights((input_size * num_matrices, output_size))
        x = torch.matmul(x, weights)
        biases = self._gconv_params.get_biases(output_size, bias_start)
        x += biases
        return torch.reshape(x, [batch_size, self._num_nodes * output_size])
