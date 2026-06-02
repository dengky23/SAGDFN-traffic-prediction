"""
SAGDFN training entry point.
Usage:
    python train.py --config_filename configs/metr-la.yaml
    python train.py --config_filename configs/carpark.yaml --device cuda:0
"""

from __future__ import absolute_import, division, print_function

import argparse
import yaml

from src.train import SAGDFNTrainer
import torch


def main(args):
    with open(args.config_filename, 'r') as f:
        config = yaml.safe_load(f)

    # Device selection
    if args.device:
        device = torch.device(args.device)
    elif args.use_cpu_only:
        device = torch.device('cpu')
    else:
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    print(f"Using device: {device}")

    # Extract dataset name for logging
    dataset_name = config['data'].get('dataset_dir', 'data/METR-LA').replace('/', '_')
    trainer = SAGDFNTrainer(config, save_adj_name=dataset_name, device=device)
    trainer.train()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='SAGDFN Training')
    parser.add_argument('--config_filename', default='configs/metr-la.yaml',
                        type=str, help='Configuration filename')
    parser.add_argument('--use_cpu_only', action='store_true',
                        help='Set to true to only use cpu')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use, e.g. cuda:0, cuda:1, cpu')
    args = parser.parse_args()
    main(args)
