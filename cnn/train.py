import argparse
import json
import random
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


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = correct = count = 0
    with torch.set_grad_enabled(training):
        for x, y in tqdm(loader, leave=False, desc='Train' if training else 'Eval'):
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * y.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            count += y.size(0)
    return total_loss / count, correct / count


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
    args = parser.parse_args()
    cfg = Config(epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr,
                 num_workers=args.num_workers, freeze_backbone=args.freeze_backbone,
                 pretrained=not args.no_pretrained)
    if not (ROOT / 'data/splits/train.csv').exists():
        raise FileNotFoundError('Run python data/prepare_data.py first')
    set_seed(cfg.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device} (CPU is possible, but training can be slow)')
    train = make_loader('train', cfg, shuffle=True, augment=True)
    val = make_loader('val', cfg)
    test = make_loader('test', cfg)
    model = create_model(len(CLASSES), cfg.dropout, cfg.pretrained, cfg.freeze_backbone).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=cfg.learning_rate)
    results = ROOT / 'auswertung' / 'results'
    results.mkdir(parents=True, exist_ok=True)
    (results / 'config.json').write_text(json.dumps(asdict(cfg), indent=2), encoding='utf-8')
    checkpoint = ROOT / 'models' / 'best_efficientnet_b2.pt'
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best_loss = float('inf')
    stale = 0
    history = []
    for epoch in range(1, cfg.epochs + 1):
        tl, ta = run_epoch(model, train, criterion, device, optimizer)
        vl, va = run_epoch(model, val, criterion, device)
        history.append({'epoch': epoch, 'train_loss': tl, 'train_accuracy': ta,
                        'val_loss': vl, 'val_accuracy': va})
        print(f'Epoch {epoch:02d}: train loss={tl:.4f} acc={ta:.4f}; val loss={vl:.4f} acc={va:.4f}')
        if vl < best_loss - 1e-5:
            best_loss, stale = vl, 0
            torch.save({'state_dict': model.state_dict(), 'classes': CLASSES,
                        'config': asdict(cfg), 'best_epoch': epoch}, checkpoint)
        else:
            stale += 1
            if stale >= cfg.patience:
                print('Early stopping: no validation-loss improvement')
                break
    plot_history(history, results)
    try:
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
    except TypeError:
        saved = torch.load(checkpoint, map_location=device)
    model.load_state_dict(saved['state_dict'])
    y_true, y_pred = predict(model, test, device)
    report_metrics(y_true, y_pred, results)
    import pandas as pd
    paths = test.dataset.df['path'].tolist()
    pd.DataFrame({'path': paths, 'label_true': [CLASSES[i] for i in y_true],
                  'label_pred': [CLASSES[i] for i in y_pred]}).to_csv(results / 'test_predictions.csv', index=False)
    print('Done. Outputs:', results)

if __name__ == '__main__':
    main()
