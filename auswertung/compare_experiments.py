"""Compare separately saved runs using validation accuracy, never test accuracy."""
import argparse
import json
from pathlib import Path

from cnn.config import ROOT


def collect_comparison(root: Path):
    runs = []
    previous_accuracy = None
    for directory in sorted(root.iterdir()):
        summary_path = directory / 'training_summary.json'
        config_path = directory / 'config.json'
        if not directory.is_dir() or not summary_path.is_file() or not config_path.is_file():
            continue
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        config = json.loads(config_path.read_text(encoding='utf-8'))
        accuracy = summary['val_accuracy_at_best_loss']
        runs.append({
            'run': directory.name,
            'batch_size': config['batch_size'],
            'amp': config.get('amp', False),
            'class_weights': config['use_class_weights'],
            'learning_rate': config['learning_rate'],
            'epochs_completed': summary['epochs_completed'],
            'best_epoch': summary['best_epoch'],
            'best_val_loss': summary['best_val_loss'],
            'val_accuracy': accuracy,
            'delta_previous_percentage_points': (None if previous_accuracy is None
                                                else 100 * (accuracy - previous_accuracy)),
        })
        previous_accuracy = accuracy
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT / 'auswertung/results/ablation')
    args = parser.parse_args()
    runs = collect_comparison(args.root)
    if not runs:
        parser.error(f'No completed experiments found in {args.root}')
    print(f'{"Run":30} {"Batch":>5} {"AMP":>5} {"Weights":>7} {"LR":>8} {"Val acc":>9} {"Delta pp":>9}')
    for run in runs:
        delta = run['delta_previous_percentage_points']
        delta_text = '-' if delta is None else f'{delta:+.2f}'
        print(f'{run["run"]:30} {run["batch_size"]:5} {str(run["amp"]):>5} '
              f'{str(run["class_weights"]):>7} {run["learning_rate"]:8g} '
              f'{100 * run["val_accuracy"]:8.2f}% {delta_text:>9}')
    best = max(runs, key=lambda run: run['val_accuracy'])
    comparison = {
        'comparison_metric': 'validation accuracy at the checkpoint selected by validation loss',
        'runs': runs,
        'best_run': best['run'],
    }
    (args.root / 'comparison.json').write_text(json.dumps(comparison, indent=2), encoding='utf-8')
    print('Best validation accuracy:', best['run'])
    print('Each delta compares adjacent completed runs; it is not an independent factorial experiment.')


if __name__ == '__main__':
    main()
