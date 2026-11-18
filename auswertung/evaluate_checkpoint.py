"""Evaluate one validation-selected checkpoint without retraining or overwriting test results."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from cnn.config import CLASSES, Config
from cnn.dataset import make_loader
from cnn.model import create_model
from cnn.train import predict, set_seed
from .evaluate import report_metrics


def evaluate_checkpoint(run_dir: Path):
    summary_path = run_dir / 'training_summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    if summary['test_evaluated'] or any((run_dir / name).exists() for name in
                                       ('metriken_gesamt.json', 'test_predictions.csv')):
        raise FileExistsError(f'Test results already exist for {run_dir}; refusing to reevaluate or overwrite them')
    saved = torch.load(run_dir / 'best_efficientnet_b2.pt', map_location='cpu', weights_only=True)
    if tuple(saved['classes']) != CLASSES:
        raise ValueError('Checkpoint class order does not match the current dataset')
    cfg = Config(**saved['config'])
    set_seed(cfg.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = create_model(len(CLASSES), cfg.dropout, pretrained=False,
                         freeze_backbone=cfg.freeze_backbone).to(device)
    model.load_state_dict(saved['state_dict'])
    test = make_loader('test', cfg)
    actual, predicted = predict(model, test, device)  # Float32, including for AMP-trained checkpoints
    metrics = report_metrics(actual, predicted, run_dir)
    pd.DataFrame({
        'path': test.dataset.df['path'].tolist(),
        'label_true': [CLASSES[i] for i in actual],
        'label_pred': [CLASSES[i] for i in predicted],
    }).to_csv(run_dir / 'test_predictions.csv', index=False)
    summary['test_evaluated'] = True
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    evaluate_checkpoint(args.run_dir)
    print('Test evaluation complete. Outputs:', args.run_dir)


if __name__ == '__main__':
    main()
