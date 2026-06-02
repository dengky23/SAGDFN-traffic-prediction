"""
Model comparison script: SAGDFN vs LSTM baseline.

Run after training SAGDFN to compare against the LSTM baseline.
Usage:
    python compare_models.py --config_filename configs/metr-la.yaml
"""

import argparse
import yaml
import torch
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.train import SAGDFNTrainer, set_seed
from src.models.lstm import LSTMBaseline, train_lstm_baseline
from src.data import load_traffic_data
from src.evaluate import evaluate_model, format_results_table


def main(args):
    with open(args.config_filename, 'r') as f:
        config = yaml.safe_load(f)

    device = torch.device(args.device if args.device else
                         'cuda:0' if torch.cuda.is_available() else 'cpu')
    set_seed(config['train'].get('seed', 42))

    data_kwargs = config['data']
    model_kwargs = config['model']
    train_kwargs = config['train']

    print(f"Loading data from {data_kwargs['dataset_dir']}...")
    data, train_feas, max_value, _ = load_traffic_data(
        data_kwargs, model_kwargs, train_kwargs, device
    )

    num_nodes = model_kwargs['num_nodes']
    input_dim = model_kwargs['input_dim']
    output_dim = model_kwargs['output_dim']
    horizon = model_kwargs['horizon']
    seq_len = model_kwargs['seq_len']

    results = {}

    # ── 1. Evaluate SAGDFN (if checkpoint exists) ──
    sagdfn_ckpt = 'outputs/models/epo%d.tar' % train_kwargs.get('epoch', 0)
    if os.path.exists(sagdfn_ckpt) or train_kwargs.get('epoch', 0) == 0:
        print("Training SAGDFN model...")
        trainer = SAGDFNTrainer(config, device=device)
        trainer.train()
        sagdfn_model = trainer.model
        sagdfn_result = evaluate_model(
            sagdfn_model, data['test_loader'],
            trainer.standard_scaler, train_feas, device, max_value
        )
        results['SAGDFN'] = sagdfn_result
        print(f"SAGDFN Test: MAE={sagdfn_result['mae']:.4f}, RMSE={sagdfn_result['rmse']:.4f}")
    else:
        print(f"SAGDFN checkpoint not found at {sagdfn_ckpt}, skipping")

    # ── 2. Train & Evaluate LSTM Baseline ──
    print("\nTraining LSTM baseline...")
    lstm = LSTMBaseline(
        num_nodes=num_nodes,
        input_dim=input_dim,
        output_dim=output_dim,
        horizon=horizon,
        hidden_dim=128,
        num_layers=2,
        device=device,
    ).to(device)

    lstm, train_losses, val_losses = train_lstm_baseline(
        lstm, data['train_loader'], data['scaler'], train_feas, device,
        epochs=args.lstm_epochs, lr=args.lstm_lr,
        val_loader=data['val_loader'], patience=args.patience,
    )

    lstm_result = evaluate_model(
        lstm, data['test_loader'],
        data['scaler'], train_feas, device, max_value
    )
    results['LSTM'] = lstm_result
    print(f"LSTM Test: MAE={lstm_result['mae']:.4f}, RMSE={lstm_result['rmse']:.4f}")

    # ── 3. Print Comparison Table ──
    print("\n" + "=" * 60)
    print("Model Comparison Results")
    print("=" * 60)
    print(format_results_table(results))

    # Save results
    os.makedirs('outputs/results', exist_ok=True)
    import json
    with open('outputs/results/comparison.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("\nResults saved to outputs/results/comparison.json")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_filename', default='configs/metr-la.yaml')
    parser.add_argument('--device', default=None)
    parser.add_argument('--lstm_epochs', type=int, default=100)
    parser.add_argument('--lstm_lr', type=float, default=0.001)
    parser.add_argument('--patience', type=int, default=20)
    args = parser.parse_args()
    main(args)
