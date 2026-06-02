"""
Training loop for SAGDFN model.
Refactored from original supervisor.py: removed hardcoded device, added seed, fixed paths.
"""

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import os
import time
import logging

from src.utils import get_logger
from src.data import load_traffic_data, prepare_data
from src.models.sagdfn import SAGDFNModel
from src.models.loss import masked_mae_loss, masked_mape_loss, masked_mse_loss


def set_seed(seed):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SAGDFNTrainer:
    """Handles model training, evaluation, and checkpointing."""

    def __init__(self, config, save_adj_name='sagdfn', device=None):
        self._kwargs = config
        self._data_kwargs = config.get('data')
        self._model_kwargs = config.get('model')
        self._train_kwargs = config.get('train')
        self.save_adj_name = save_adj_name

        # Device configuration
        self._device = device if device is not None else \
            torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        # Set random seed
        seed = self._train_kwargs.get('seed', 42)
        set_seed(seed)

        # Logging
        self._log_dir = self._get_log_dir(config)
        os.makedirs(self._log_dir, exist_ok=True)
        self._writer = SummaryWriter(os.path.join('runs', self._log_dir))
        log_level = config.get('log_level', 'INFO')
        self._logger = get_logger(
            self._log_dir, __name__, 'info.log',
            level=getattr(logging, str(log_level).upper(), logging.INFO)
        )

        # Load data
        self._data, self._train_feas, self.max_value, self.adj_mx = \
            load_traffic_data(self._data_kwargs, self._model_kwargs,
                            self._train_kwargs, self._device)
        self.standard_scaler = self._data['scaler']

        # Model dimensions
        self.num_nodes = int(self._model_kwargs.get('num_nodes', 1))
        self.input_dim = int(self._model_kwargs.get('input_dim', 1))
        self.seq_len = int(self._model_kwargs.get('seq_len', 12))
        self.output_dim = int(self._model_kwargs.get('output_dim', 1))
        self.horizon = int(self._model_kwargs.get('horizon', 1))
        self.use_curriculum_learning = bool(
            self._model_kwargs.get('use_curriculum_learning', False)
        )
        self.threshold = self._model_kwargs.get('threshold', 0.5)

        # Optimizer config
        self.opt_type = self._train_kwargs.get('optimizer', 'adam')
        self.max_grad_norm = self._train_kwargs.get('max_grad_norm', 5.0)

        # Build model
        self.model = SAGDFNModel(self._logger, device=self._device,
                                **self._model_kwargs)
        self.model = self.model.to(self._device)
        self._logger.info("Model created. Threshold: {}".format(self.threshold))

        # Load checkpoint if specified
        self._epoch_num = self._train_kwargs.get('epoch', 0)
        if self._epoch_num > 0:
            self.load_model()

    @staticmethod
    def _get_log_dir(kwargs):
        log_dir = kwargs['train'].get('log_dir')
        if log_dir is None:
            batch_size = kwargs['data'].get('batch_size')
            learning_rate = kwargs['train'].get('base_lr')
            max_diffusion_step = kwargs['model'].get('max_diffusion_step')
            num_rnn_layers = kwargs['model'].get('num_rnn_layers')
            rnn_units = kwargs['model'].get('rnn_units')
            structure = '-'.join(['%d' % rnn_units for _ in range(num_rnn_layers)])
            horizon = kwargs['model'].get('horizon')
            filter_type = kwargs['model'].get('filter_type')
            filter_type_abbr = 'L'
            if filter_type == 'random_walk':
                filter_type_abbr = 'R'
            elif filter_type == 'dual_random_walk':
                filter_type_abbr = 'DR'
            run_id = 'SAGDFN_%s_%d_h_%d_%s_lr_%g_bs_%d_%s/' % (
                filter_type_abbr, max_diffusion_step, horizon,
                structure, learning_rate, batch_size,
                time.strftime('%m%d%H%M%S'))
            base_dir = kwargs.get('base_dir', 'outputs/logs')
            log_dir = os.path.join(base_dir, run_id)
        return log_dir

    def save_model(self, epoch):
        save_dir = 'outputs/models'
        os.makedirs(save_dir, exist_ok=True)
        config = dict(self._kwargs)
        config['model_state_dict'] = self.model.state_dict()
        config['epoch'] = epoch
        path = os.path.join(save_dir, 'epo%d.tar' % epoch)
        torch.save(config, path)
        self._logger.info("Saved model at {}".format(epoch))
        return path

    def load_model(self):
        path = 'outputs/models/epo%d.tar' % self._epoch_num
        assert os.path.exists(path), 'Weights at epoch %d not found' % self._epoch_num
        checkpoint = torch.load(path, map_location='cpu')
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self._logger.info("Loaded model at {}".format(self._epoch_num))

    def _prepare_data(self, x, y):
        return prepare_data(x, y, self.seq_len, self.num_nodes,
                          self.input_dim, self.output_dim,
                          self.horizon, self._device)

    def _compute_loss(self, y_true, y_predicted, max_value):
        """Compute masked MAE loss, with special rescaling for Carpark data."""
        num_nodes = max_value.shape[0]
        if num_nodes == 1918:  # Carpark1918 dataset
            y_true = self.standard_scaler.inverse_transform(y_true)
            y_true = y_true * max_value
            y_predicted = self.standard_scaler.inverse_transform(y_predicted)
            y_predicted = y_predicted * max_value
            return masked_mae_loss(y_predicted, y_true) / 182.0
        else:
            y_true = self.standard_scaler.inverse_transform(y_true)
            y_predicted = self.standard_scaler.inverse_transform(y_predicted)
            return masked_mae_loss(y_predicted, y_true)

    @torch.no_grad()
    def evaluate(self, dataset='val', batches_seen=0):
        """Evaluate model on given dataset split."""
        self.model.eval()
        iterator = self._data['{}_loader'.format(dataset)].get_iterator()
        losses, mapes, mses = [], [], []
        l_3, m_3, r_3 = [], [], []
        l_6, m_6, r_6 = [], [], []
        l_12, m_12, r_12 = [], [], []

        max_val = torch.Tensor(self.max_value).to(self._device)

        for x, y in iterator:
            x, y = self._prepare_data(x, y)
            output, _, _ = self.model(x, self._train_feas, y, 100 * 50, 100 * 50)
            loss = self._compute_loss(y, output, max_val)
            y_true = self.standard_scaler.inverse_transform(y)
            y_pred = self.standard_scaler.inverse_transform(output)

            mapes.append(masked_mape_loss(y_pred, y_true).item())
            mses.append(masked_mse_loss(y_pred, y_true).item())
            losses.append(loss.item())

            # Horizon-specific metrics
            for idx, (L, M, R, step) in enumerate(
                [(l_3, m_3, r_3, 2), (l_6, m_6, r_6, 5), (l_12, m_12, r_12, 11)]
            ):
                L.append(masked_mae_loss(y_pred[step:step + 1], y_true[step:step + 1]).item())
                M.append(masked_mape_loss(y_pred[step:step + 1], y_true[step:step + 1]).item())
                R.append(masked_mse_loss(y_pred[step:step + 1], y_true[step:step + 1]).item())

        mean_loss = np.mean(losses)
        mean_mape = np.mean(mapes)
        mean_rmse = np.sqrt(np.mean(mses))

        if dataset == 'test':
            self._logger.info(
                'Test: mae: {:.4f}, mape: {:.4f}, rmse: {:.4f}'.format(
                    mean_loss, mean_mape, mean_rmse))
            for mins, L, M, R in [
                (15, l_3, m_3, r_3), (30, l_6, m_6, r_6), (60, l_12, m_12, r_12)
            ]:
                self._logger.info(
                    'Horizon {}mins: mae: {:.4f}, mape: {:.4f}, rmse: {:.4f}'.format(
                        mins, np.mean(L), np.mean(M), np.sqrt(np.mean(R))))

        self._writer.add_scalar('{} loss'.format(dataset), mean_loss, batches_seen)
        return mean_loss, mean_mape, mean_rmse

    @torch.no_grad()
    def predict(self, dataset='val', batches_seen=0):
        """Generate predictions for a dataset split."""
        self.model.eval()
        iterator = self._data['{}_loader'.format(dataset)].get_iterator()
        losses, mapes, mses = [], [], []
        l_3, m_3, r_3 = [], [], []
        l_6, m_6, r_6 = [], [], []
        l_12, m_12, r_12 = [], [], []
        y_truths, y_preds = [], []

        max_val = torch.Tensor(self.max_value).to(self._device)

        for x, y in iterator:
            x, y = self._prepare_data(x, y)
            output, _, adj_save = self.model(x, self._train_feas, y, 100 * 50, 100 * 50)
            loss = self._compute_loss(y, output, max_val)
            y_true = self.standard_scaler.inverse_transform(y)
            y_pred = self.standard_scaler.inverse_transform(output)

            mapes.append(masked_mape_loss(y_pred, y_true).item())
            mses.append(masked_mse_loss(y_pred, y_true).item())
            losses.append(loss.item())

            y_truths.append(y_true.cpu())
            y_preds.append(y_pred.cpu())

            for idx, (L, M, R, step) in enumerate(
                [(l_3, m_3, r_3, 2), (l_6, m_6, r_6, 5), (l_12, m_12, r_12, 11)]
            ):
                L.append(masked_mae_loss(y_pred[step:step + 1], y_true[step:step + 1]).item())
                M.append(masked_mape_loss(y_pred[step:step + 1], y_true[step:step + 1]).item())
                R.append(masked_mse_loss(y_pred[step:step + 1], y_true[step:step + 1]).item())

        y_preds = np.concatenate(y_preds, axis=1)
        y_truths = np.concatenate(y_truths, axis=1)

        # Save predictions for test set
        dataset_dir = self._data_kwargs.get('dataset_dir', '')
        if dataset in ['test']:
            suffix = 'carpark' if 'CARPARK' in dataset_dir else 'METR'
            np.savez_compressed('./outputs/results/y_preds_{}.npz'.format(suffix), y_preds)
            np.savez_compressed('./outputs/results/y_truths_{}.npz'.format(suffix), y_truths)

            # Report horizon-specific MAE
            error = y_preds - y_truths
            error_tensor = torch.from_numpy(error)
            error_ratio = torch.mean(abs(error_tensor), [1]).cpu().numpy()
            error_scaled = error_ratio * self.max_value
            a = np.mean(error_scaled, axis=1)
            self._logger.info(
                'Test MAE for 15/30/60 mins: {:.4f}, {:.4f}, {:.4f}'.format(
                    a[2], a[5], a[11]))

        mean_loss = np.mean(losses)
        mean_mape = np.mean(mapes)
        mean_rmse = np.sqrt(np.mean(mses))

        if dataset in ['test']:
            self._logger.info(
                'Test: mae: {:.4f}, mape: {:.4f}, rmse: {:.4f}'.format(
                    mean_loss, mean_mape, mean_rmse))
            for mins, L, M, R in [
                (15, l_3, m_3, r_3), (30, l_6, m_6, r_6), (60, l_12, m_12, r_12)
            ]:
                self._logger.info(
                    'Horizon {}mins: mae: {:.4f}, mape: {:.4f}, rmse: {:.4f}'.format(
                        mins, np.mean(L), np.mean(M), np.sqrt(np.mean(R))))

        self._writer.add_scalar('{} loss'.format(dataset), mean_loss, batches_seen)
        return mean_loss, mean_mape, mean_rmse

    def train(self, **kwargs):
        """Main training loop."""
        kwargs.update(self._train_kwargs)
        base_lr = kwargs.get('base_lr', 0.001)
        steps = kwargs.get('steps', [20, 40, 60])
        patience = kwargs.get('patience', 100)
        epochs = kwargs.get('epochs', 100)
        lr_decay_ratio = kwargs.get('lr_decay_ratio', 0.1)
        log_every = kwargs.get('log_every', 1)
        save_model = kwargs.get('save_model', 0)
        test_every_n_epochs = kwargs.get('test_every_n_epochs', 10)
        epsilon = kwargs.get('epsilon', 1e-3)

        min_val_loss = float('inf')
        wait = 0
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=base_lr, eps=epsilon
        )
        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=steps, gamma=float(lr_decay_ratio)
        )

        self._logger.info('Start training ...')
        num_batches = self._data['train_loader'].num_batch
        self._logger.info("num_batches:{}".format(num_batches))
        batches_seen = num_batches * self._epoch_num

        for epoch_num in range(self._epoch_num, epochs):
            self.model.train()
            train_iterator = self._data['train_loader'].get_iterator()
            losses = []
            start_time = time.time()

            for batch_idx, (x, y) in enumerate(train_iterator):
                optimizer.zero_grad()
                x, y = self._prepare_data(x, y)
                output, _, _ = self.model(
                    x, self._train_feas, y, batches_seen, batch_idx
                )
                loss = self._compute_loss(
                    y, output, torch.Tensor(self.max_value).to(self._device)
                )
                losses.append(loss.item())
                self._logger.debug(str(loss.item()))
                batches_seen += 1
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                optimizer.step()

            self._logger.info("epoch complete")
            lr_scheduler.step()
            end_time = time.time()

            val_loss, val_mape, val_rmse = self.evaluate(
                dataset='val', batches_seen=batches_seen)
            end_time2 = time.time()

            self._writer.add_scalar('training loss', np.mean(losses), batches_seen)

            if (epoch_num % log_every) == log_every - 1:
                self._logger.info(
                    'Epoch [{}/{}] ({}) train_mae: {:.4f}, val_mae: {:.4f}, '
                    'val_mape: {:.4f}, val_rmse: {:.4f}, lr: {:.6f}, '
                    '{:.1f}s, {:.1f}s'.format(
                        epoch_num, epochs, batches_seen,
                        np.mean(losses), val_loss, val_mape, val_rmse,
                        lr_scheduler.get_last_lr()[0],
                        end_time - start_time, end_time2 - start_time))

            if (epoch_num % test_every_n_epochs) == test_every_n_epochs - 1:
                test_loss, test_mape, test_rmse = self.evaluate(
                    dataset='test', batches_seen=batches_seen)
                self._logger.info(
                    'Epoch [{}/{}] ({}) train_mae: {:.4f}, test_mae: {:.4f}, '
                    'test_mape: {:.4f}, test_rmse: {:.4f}'.format(
                        epoch_num, epochs, batches_seen,
                        np.mean(losses), test_loss, test_mape, test_rmse))

            if val_loss < min_val_loss:
                wait = 0
                if save_model:
                    model_file_name = self.save_model(epoch_num)
                    self._logger.info(
                        'Val loss decrease from {:.4f} to {:.4f}, saving to {}'.format(
                            min_val_loss, val_loss, model_file_name))
                min_val_loss = val_loss

                test_loss, test_mape, test_rmse = self.predict(
                    dataset='test', batches_seen=batches_seen)
                end_time3 = time.time()
                self._logger.info(
                    'Epoch [{}/{}] ({}) train_mae: {:.4f}, test_mae: {:.4f}, '
                    'test_mape: {:.4f}, test_rmse: {:.4f}, '
                    'val_time: {:.1f}s, test_time: {:.1f}s'.format(
                        epoch_num, epochs, batches_seen,
                        np.mean(losses), test_loss, test_mape, test_rmse,
                        end_time2 - end_time, end_time3 - end_time2))
            else:
                wait += 1
                if wait == patience:
                    self._logger.warning('Early stopping at epoch: %d' % epoch_num)
                    break
