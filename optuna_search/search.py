"""Persistent, single-worker Optuna search; never evaluate test data inside a trial."""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import platform
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import optuna
import pandas as pd
import torch
from filelock import FileLock
from optuna.trial import TrialState
from torch import nn

from auswertung.evaluate import plot_history
from auswertung.evaluate_checkpoint import evaluate_checkpoint
from cnn.config import CLASSES, ROOT, Config
from cnn.dataset import make_loader
from cnn.model import create_model
from cnn.train import compute_class_weights, run_epoch, set_seed


SEARCH_SPACE = {
    'learning_rate': {'low': 3e-5, 'high': 8e-4, 'log': True},
    'dropout': {'low': .1, 'high': .6, 'step': .1},
    'weight_decay': {'low': 1e-6, 'high': 1e-2, 'log': True},
    'batch_size': [32, 64],
    'image_size': [224, 260],
    'use_class_weights': [False, True],
    'label_smoothing': [0., .05, .1],
}
SOURCE_FILES = (
    'optuna_search/search.py', 'optuna_search/__main__.py',
    'cnn/config.py', 'cnn/dataset.py', 'cnn/model.py', 'cnn/train.py',
    'auswertung/evaluate.py', 'auswertung/evaluate_checkpoint.py',
)
SELECTION_METRIC = 'val_accuracy_then_val_loss'


def write_json(path, value):
    """Replace atomically so interrupted jobs never leave half-written JSON files."""
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def sample_parameters(trial):
    parameters = {}
    for name, choices in SEARCH_SPACE.items():
        parameters[name] = (trial.suggest_float(name, **choices) if isinstance(choices, dict)
                            else trial.suggest_categorical(name, choices))
    return parameters


def is_better(accuracy, loss, best_accuracy, best_loss):
    return accuracy > best_accuracy or (accuracy == best_accuracy and loss < best_loss)


def train_trial(trial, output, *, epochs, patience, seed, num_workers, device):
    parameters = sample_parameters(trial)
    cfg = Config(seed=seed, epochs=epochs, patience=patience, num_workers=num_workers,
                 amp=device.type == 'cuda', batch_size=parameters['batch_size'],
                 image_size=parameters['image_size'], dropout=parameters['dropout'],
                 learning_rate=parameters['learning_rate'],
                 use_class_weights=parameters['use_class_weights'])
    run = Path(output) / 'trials' / f'trial_{trial.number:03d}'
    run.mkdir(parents=True, exist_ok=False)
    write_json(run / 'config.json', asdict(cfg))
    write_json(run / 'hyperparameters.json', {**parameters, 'optimizer': 'AdamW',
               'scheduler': 'CosineAnnealingLR', 'eta_min_factor': .01})
    trial.set_user_attr('run_dir', str(run.relative_to(output)))
    print(f'\nTrial {trial.number}: {json.dumps(parameters)}', flush=True)
    set_seed(seed)
    # Only these two splits are loaded by the objective.
    train = make_loader('train', cfg, shuffle=True, augment=True)
    val = make_loader('val', cfg)
    model = create_model(len(CLASSES), cfg.dropout, pretrained=True, freeze_backbone=False).to(device)
    weights = compute_class_weights(train.dataset.df['label']).to(device) if cfg.use_class_weights else None
    if weights is not None:
        write_json(run / 'class_weights.json', dict(zip(CLASSES, weights.cpu().tolist())))
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=parameters['label_smoothing'])
    validation_criterion = nn.CrossEntropyLoss()  # unweighted and unsmoothed in every trial
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                                  weight_decay=parameters['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=cfg.learning_rate * .01)
    scaler = torch.amp.GradScaler('cuda') if cfg.amp else None
    history = []
    best_accuracy, best_loss, best_epoch, stale = -1., float('inf'), None, 0
    started = time.monotonic()
    summary = {'test_evaluated': False, 'selection_metric': SELECTION_METRIC,
               'training_precision': 'amp_float16' if cfg.amp else 'float32',
               'trial_number': trial.number, 'status': 'RUNNING'}
    write_json(run / 'training_summary.json', summary)
    try:
        for epoch in range(1, epochs + 1):
            epoch_started = time.monotonic()
            tl, ta = run_epoch(model, train, criterion, device, optimizer, amp=cfg.amp, scaler=scaler)
            vl, va = run_epoch(model, val, validation_criterion, device)
            if not all(math.isfinite(value) for value in (tl, ta, vl, va)):
                raise FloatingPointError('Non-finite training/validation metrics')
            history.append({'epoch': epoch, 'train_loss': tl, 'train_accuracy': ta,
                            'val_loss': vl, 'val_accuracy': va,
                            'learning_rate': optimizer.param_groups[0]['lr'],
                            'seconds': time.monotonic() - epoch_started})
            if is_better(va, vl, best_accuracy, best_loss):
                best_accuracy, best_loss, best_epoch, stale = va, vl, epoch, 0
                checkpoint = run / 'best_efficientnet_b2.pt'
                temporary = checkpoint.with_suffix('.pt.tmp')
                # Extra optimizer settings are deliberately NOT added to Config.
                torch.save({'state_dict': model.state_dict(), 'classes': CLASSES,
                            'config': asdict(cfg), 'best_epoch': epoch}, temporary)
                temporary.replace(checkpoint)
            else:
                stale += 1
            summary.update(epochs_completed=len(history), best_epoch=best_epoch,
                           val_accuracy_at_selected_checkpoint=best_accuracy,
                           val_loss_at_selected_checkpoint=best_loss,
                           min_val_loss=min(row['val_loss'] for row in history),
                           max_val_accuracy=best_accuracy, seconds=time.monotonic() - started)
            write_json(run / 'training_summary.json', summary)
            pd.DataFrame(history).to_csv(run / 'training_history.csv', index=False)
            trial.set_user_attr('selected_val_loss', best_loss)
            trial.set_user_attr('best_epoch', best_epoch)
            trial.report(best_accuracy, step=epoch)
            print(f'Trial {trial.number:02d} epoch {epoch:02d}/{epochs}: '
                  f'train={ta:.4%} val={va:.4%} val_loss={vl:.5f} '
                  f'best={best_accuracy:.4%} ({history[-1]["seconds"]:.1f}s)', flush=True)
            scheduler.step()
            if trial.should_prune():
                raise optuna.TrialPruned(f'Pruned after epoch {epoch}; best val accuracy {best_accuracy:.4%}')
            if stale >= patience:
                print(f'Trial {trial.number}: early stopping at epoch {epoch}', flush=True)
                break
        summary['status'] = 'COMPLETE'
        return best_accuracy
    except optuna.TrialPruned:
        summary['status'] = 'PRUNED'
        raise
    except BaseException as error:
        summary.update(status='FAIL', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        summary['seconds'] = time.monotonic() - started
        write_json(run / 'training_summary.json', summary)
        if history:
            plot_history(history, run)


def select_best_trial(study):
    completed = [trial for trial in study.trials if trial.state == TrialState.COMPLETE]
    if not completed:
        raise ValueError('No completed trials available for selection')
    return min(completed, key=lambda trial: (-trial.value, trial.user_attrs['selected_val_loss'], trial.number))


def export_progress(study, output):
    study.trials_dataframe().to_csv(output / 'trials.csv', index=False)
    completed = [trial for trial in study.trials if trial.state == TrialState.COMPLETE]
    states = {state.name: sum(trial.state == state for trial in study.trials) for state in TrialState}
    progress = {'states': states, 'test_used_for_search': False}
    if completed:
        best = select_best_trial(study)
        progress.update(best_trial=best.number, best_val_accuracy=best.value,
                        best_selected_val_loss=best.user_attrs['selected_val_loss'], best_params=best.params)
    write_json(output / 'progress.json', progress)


def build_contract(args, device):
    return {
        'study_name': args.study_name, 'trial_budget': args.trials, 'seed': args.seed, 'epochs': args.epochs,
        'patience': args.patience, 'num_workers': args.num_workers,
        'device': str(device), 'amp': device.type == 'cuda',
        'architecture': 'EfficientNet-B2: 1408 -> 256 -> 256 -> 5',
        'pretrained': True, 'freeze_backbone': False, 'classes': list(CLASSES),
        'search_space': SEARCH_SPACE, 'selection_metric': SELECTION_METRIC,
        'optimizer': 'AdamW', 'scheduler': {'type': 'CosineAnnealingLR', 'eta_min_factor': .01},
        'sampler': {'type': 'TPESampler', 'n_startup_trials': 5,
                    'resume_seed_rule': 'seed + number of already allocated trials'},
        'pruner': {'type': 'MedianPruner', 'n_startup_trials': 5, 'n_warmup_steps': 5, 'n_min_trials': 3},
        'split_sha256': {split: sha256(ROOT / f'data/splits/{split}.csv') for split in ('train', 'val', 'test')},
        'source_sha256': {name: sha256(ROOT / name) for name in SOURCE_FILES},
        'software': {name: importlib.metadata.version(name) for name in
                     ('torch', 'torchvision', 'optuna', 'numpy', 'pandas', 'Pillow', 'filelock')},
        'python': platform.python_version(), 'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
    }


def initialize_output(output, contract):
    path = output / 'study_config.json'
    if path.is_file():
        if json.loads(path.read_text(encoding='utf-8')) != contract:
            raise ValueError('Study contract changed (settings, code, splits or software). Use a new output directory.')
    else:
        if any(output.iterdir()):
            raise FileExistsError(f'Refusing to adopt a nonempty study directory: {output}')
        write_json(path, contract)
        for name in SOURCE_FILES:
            destination = output / 'source' / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, destination)


def finalize_selection(study, output, budget):
    best = select_best_trial(study)
    run = output / best.user_attrs['run_dir']
    selection = {
        'study_name': study.study_name, 'selection_metric': SELECTION_METRIC,
        'trial_budget': budget, 'selected_trial': best.number, 'selected_run': best.user_attrs['run_dir'],
        'val_accuracy': best.value, 'val_loss': best.user_attrs['selected_val_loss'],
        'best_epoch': best.user_attrs['best_epoch'], 'parameters': best.params,
        'checkpoint_sha256': sha256(run / 'best_efficientnet_b2.pt'),
        'test_used_for_selection': False,
    }
    path = output / 'selection.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != selection:
            raise ValueError('Selection is frozen; do not continue searching after selecting/evaluating a model.')
    else:
        write_json(path, selection)  # commit the validation-only choice BEFORE accessing test data
    return run


def run_search(args):
    output = args.output_dir.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    # Lock beside, not inside, the study so empty-directory protection remains meaningful.
    with FileLock(str(output) + '.lock', timeout=0):
        device = torch.device(args.device if args.device != 'auto' else
                              ('cuda' if torch.cuda.is_available() else 'cpu'))
        if device.type == 'cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA requested but unavailable')
        output.mkdir(parents=True, exist_ok=True)
        initialize_output(output, build_contract(args, device))
        storage = optuna.storages.RDBStorage(
            url=f'sqlite:///{output / "study.sqlite3"}', engine_kwargs={'connect_args': {'timeout': 60}})
        study = optuna.create_study(study_name=args.study_name, storage=storage, load_if_exists=True,
                                    direction='maximize')
        if study.direction != optuna.study.StudyDirection.MAXIMIZE:
            raise ValueError('Expected a maximizing study')
        frozen = output / 'selection.json'
        if frozen.exists():
            selected = json.loads(frozen.read_text(encoding='utf-8'))
            if selected['trial_budget'] != args.trials:
                raise ValueError('Selection already frozen; a new search requires a separate study directory.')
        # The exclusive lock proves no other worker is active. Keep interrupted trials, but mark them failed.
        for trial in study.get_trials(states=(TrialState.RUNNING,)):
            study.tell(trial.number, state=TrialState.FAIL)
            summary_path = output / 'trials' / f'trial_{trial.number:03d}' / 'training_summary.json'
            if summary_path.exists():
                summary = json.loads(summary_path.read_text(encoding='utf-8'))
                summary.update(status='FAIL', error='Interrupted process; restarted as a fresh trial, not mid-epoch')
                write_json(summary_path, summary)
        # Resume is safe, but not bit-identical to an uninterrupted sampler RNG stream.
        study.sampler = optuna.samplers.TPESampler(seed=args.seed + len(study.trials), n_startup_trials=5)
        study.pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5, n_min_trials=3)
        if not study.trials:
            # Two transparent, sensible starting points; both count toward the same total budget.
            common = dict(learning_rate=3e-4, weight_decay=1e-5, batch_size=64,
                          use_class_weights=True, label_smoothing=0.)
            study.enqueue_trial({**common, 'dropout': .5, 'image_size': 224})
            if args.trials > 1:
                study.enqueue_trial({**common, 'dropout': .3, 'image_size': 260})
        attempted = sum(trial.state != TrialState.WAITING for trial in study.trials)
        remaining = max(0, args.trials - attempted)
        if frozen.exists() and remaining:
            raise ValueError('Cannot add trials after freezing the selection')
        print(f'Study {args.study_name}: {attempted}/{args.trials} attempted; '
              f'{remaining} remaining on {device}. Results: {output}', flush=True)

        def objective(trial):
            try:
                return train_trial(trial, output, epochs=args.epochs, patience=args.patience,
                                   seed=args.seed, num_workers=args.num_workers, device=device)
            finally:
                # Release each trial before starting another; OOM trials are failures, not accuracy scores.
                gc.collect()
                if device.type == 'cuda':
                    torch.cuda.empty_cache()

        try:
            study.optimize(objective, n_trials=remaining, n_jobs=1, gc_after_trial=True,
                           catch=(torch.cuda.OutOfMemoryError, FloatingPointError),
                           callbacks=[lambda current, _: export_progress(current, output)])
        except KeyboardInterrupt:
            export_progress(study, output)
            print('Study interrupted; selection and test evaluation deferred.', flush=True)
            return
        export_progress(study, output)
        if sum(trial.state.is_finished() for trial in study.trials) < args.trials:
            print('Study interrupted before its budget was exhausted; selection and test evaluation deferred.', flush=True)
            return
        run = finalize_selection(study, output, args.trials)
        print(f'Validation winner: {run}; accuracy={select_best_trial(study).value:.4%}', flush=True)
        if args.evaluate_best:
            summary = json.loads((run / 'training_summary.json').read_text(encoding='utf-8'))
            if not summary['test_evaluated']:
                # Also refuses any existing partial test results. No trial is trained after this call.
                evaluate_checkpoint(run)
            metrics = json.loads((run / 'metriken_gesamt.json').read_text(encoding='utf-8'))
            write_json(output / 'final_result.json', {
                'selected_run': str(run.relative_to(output)), 'test_metrics': metrics,
                'target_accuracy': .97, 'target_reached': metrics['accuracy'] >= .97,
                'warning': 'Previously used test split, not a new independent holdout. Do not tune on this result.',
            })
            print(f'Final test accuracy: {metrics["accuracy"]:.4%}; target 97%', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'optuna_search/results/study_01')
    parser.add_argument('--study-name', default='efficientnet_b2_optuna_01')
    parser.add_argument('--trials', type=int, default=20, help='Total attempted trials, NOT extra trials on resume')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--patience', type=int, default=6)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--evaluate-best', action='store_true', help='Evaluate only the final validation winner on test')
    args = parser.parse_args()
    if min(args.trials, args.epochs, args.patience) < 1 or args.num_workers < 0 or args.seed < 0:
        parser.error('trials, epochs and patience must be positive; workers and seed non-negative')
    run_search(args)
