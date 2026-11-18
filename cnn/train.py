import argparse
import json
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm
from .config import Config, ROOT, CLASSES
from .dataset import make_loader
from .model import create_model
from auswertung.evaluate import plot_history, report_metrics


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_class_weights(labels):
    """Inverse-frequency weights N / (K * n_class), using training labels only."""
    counts = Counter(labels)
    unknown = set(counts) - set(CLASSES)
    if unknown:
        raise ValueError(f'Unknown training classes: {sorted(unknown)}')
    missing = [name for name in CLASSES if counts[name] == 0]
    if missing:
        raise ValueError(f'Cannot weight missing training classes: {missing}')
    frequencies = torch.tensor([counts[name] for name in CLASSES], dtype=torch.float32)
    return frequencies.sum() / (len(CLASSES) * frequencies)


def run_epoch(model, loader, criterion, device, optimizer=None, *, amp=False, scaler=None):
    training = optimizer is not None
    model.train(training)
    total_loss = correct = count = 0
    total_loss_weight = 0
    with torch.set_grad_enabled(training):
        for x, y in tqdm(loader, leave=False, desc='Train' if training else 'Eval'):
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
                loss = criterion(logits, y)
            if training:
                if scaler is None:
                    loss.backward()
                    optimizer.step()
                else:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
            # Weighted cross entropy is normalized by target weights, not batch size.
            weights = getattr(criterion, 'weight', None)
            loss_weight = y.size(0) if weights is None else weights[y].sum().item()
            total_loss += loss.item() * loss_weight
            total_loss_weight += loss_weight
            correct += (logits.argmax(dim=1) == y).sum().item()
            count += y.size(0)
    return total_loss / total_loss_weight, correct / count


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    actual, predicted = [], []
    for x, y in tqdm(loader, desc='Test'):
        logits = model(x.to(device))
        actual.extend(y.numpy().tolist())
        predicted.extend(logits.argmax(dim=1).cpu().numpy().tolist())
    return actual, predicted


def main():
    parser = argparse.ArgumentParser(description='Modified EfficientNet-B2 ship classification')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=.003)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--freeze-backbone', action='store_true')
    parser.add_argument('--no-pretrained', action='store_true')
    parser.add_argument('--amp', action='store_true', help='Use mixed precision for GPU training; validation stays float32')
    parser.add_argument('--class-weights', action='store_true', help='Weight training cross entropy by inverse training class frequency')
    parser.add_argument('--output-dir', type=Path, help='Use a separate, empty directory for this experiment and its checkpoint')
    parser.add_argument('--skip-test', action='store_true', help='Compare experiments on validation data without evaluating the test set')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.num_workers < 0:
        parser.error('epochs, batch-size and lr must be positive; num-workers must be non-negative')
    cfg = Config(epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr,
                 num_workers=args.num_workers, freeze_backbone=args.freeze_backbone,
                 pretrained=not args.no_pretrained, amp=args.amp,
                 use_class_weights=args.class_weights)
    if not (ROOT / 'data/splits/train.csv').exists():
        raise FileNotFoundError('Run python data/prepare_data.py first')
    results = args.output_dir if args.output_dir is not None else ROOT / 'auswertung' / 'results'
    if args.output_dir is not None and results.exists() and any(results.iterdir()):
        raise FileExistsError(f'Experiment directory is not empty: {results}')
    checkpoint = (results / 'best_efficientnet_b2.pt' if args.output_dir is not None
                  else ROOT / 'models' / 'best_efficientnet_b2.pt')
    set_seed(cfg.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if cfg.amp and device.type != 'cuda':
        parser.error('--amp requires a CUDA GPU')
    print(f'Device: {device} (CPU is possible, but training can be slow)')
    train = make_loader('train', cfg, shuffle=True, augment=True)
    val = make_loader('val', cfg)
    model = create_model(len(CLASSES), cfg.dropout, cfg.pretrained, cfg.freeze_backbone).to(device)
    weights = compute_class_weights(train.dataset.df['label']).to(device) if cfg.use_class_weights else None
    criterion = nn.CrossEntropyLoss(weight=weights)
    validation_criterion = nn.CrossEntropyLoss()  # same selection metric across experiments
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=cfg.learning_rate)
    scaler = torch.amp.GradScaler('cuda') if cfg.amp else None
    results.mkdir(parents=True, exist_ok=True)
    (results / 'config.json').write_text(json.dumps(asdict(cfg), indent=2), encoding='utf-8')
    if weights is not None:
        counts = Counter(train.dataset.df['label'])
        class_info = {name: {'train_count': counts[name], 'weight': weight}
                      for name, weight in zip(CLASSES, weights.cpu().tolist())}
        (results / 'class_weights.json').write_text(json.dumps(class_info, indent=2), encoding='utf-8')
        print('Training class weights:', json.dumps(class_info, indent=2))
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best_loss = float('inf')
    best_epoch = None
    stale = 0
    history = []
    for epoch in range(1, cfg.epochs + 1):
        tl, ta = run_epoch(model, train, criterion, device, optimizer, amp=cfg.amp, scaler=scaler)
        vl, va = run_epoch(model, val, validation_criterion, device)
        history.append({'epoch': epoch, 'train_loss': tl, 'train_accuracy': ta,
                        'val_loss': vl, 'val_accuracy': va})
        print(f'Epoch {epoch:02d}: train loss={tl:.4f} acc={ta:.4f}; val loss={vl:.4f} acc={va:.4f}')
        if vl < best_loss - 1e-5:
            best_loss, stale = vl, 0
            best_epoch = epoch
            torch.save({'state_dict': model.state_dict(), 'classes': CLASSES,
                        'config': asdict(cfg), 'best_epoch': epoch}, checkpoint)
        else:
            stale += 1
            if stale >= cfg.patience:
                print('Early stopping: no validation-loss improvement')
                break
    plot_history(history, results)
    best_row = next(row for row in history if row['epoch'] == best_epoch)
    summary = {
        'epochs_completed': len(history),
        'best_epoch': best_epoch,
        'best_val_loss': best_loss,
        'val_accuracy_at_best_loss': best_row['val_accuracy'],
        'max_val_accuracy': max(row['val_accuracy'] for row in history),
        'selection_metric': 'val_loss',
        'training_precision': 'amp_float16' if cfg.amp else 'float32',
        'test_evaluated': False,
    }
    summary_path = results / 'training_summary.json'
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('Training summary:', json.dumps(summary, indent=2))
    if args.skip_test:
        print('Test evaluation skipped. Outputs:', results)
        return
    try:
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
    except TypeError:
        saved = torch.load(checkpoint, map_location=device)
    model.load_state_dict(saved['state_dict'])
    test = make_loader('test', cfg)
    y_true, y_pred = predict(model, test, device)
    report_metrics(y_true, y_pred, results)
    import pandas as pd
    paths = test.dataset.df['path'].tolist()
    pd.DataFrame({'path': paths, 'label_true': [CLASSES[i] for i in y_true],
                  'label_pred': [CLASSES[i] for i in y_pred]}).to_csv(results / 'test_predictions.csv', index=False)
    summary['test_evaluated'] = True
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('Done. Outputs:', results)

if __name__ == '__main__':
    main()
