import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support,
                             ConfusionMatrixDisplay, classification_report)
from cnn.config import CLASSES


def report_metrics(y_true, y_pred, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    labels = list(range(len(CLASSES)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)
    n = cm.sum()
    tp = cm.diagonal()
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = n - tp - fp - fn
    specificity = np.divide(tn, tn + fp, out=np.zeros(len(CLASSES), dtype=float),
                            where=(tn + fp) != 0)
    # one-vs-rest class accuracy, unlike the 'per-class accuracy' figures in paper
    per_class_acc = (tp + tn) / n
    df = pd.DataFrame({
        'klasse': CLASSES, 'support': support,
        'accuracy_ovr': per_class_acc, 'precision': precision,
        'recall': recall, 'specificity_ovr': specificity, 'f1': f1,
    })
    df.to_csv(out / 'metriken_pro_klasse.csv', index=False)
    weighted = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    macro = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    overall = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision_macro': float(macro[0]), 'recall_macro': float(macro[1]), 'f1_macro': float(macro[2]),
        'precision_weighted': float(weighted[0]), 'recall_weighted': float(weighted[1]), 'f1_weighted': float(weighted[2]),
        'specificity_macro_ovr': float(specificity.mean()),
        'n_test_samples': int(n),
    }
    (out / 'metriken_gesamt.json').write_text(json.dumps(overall, indent=2), encoding='utf-8')
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(out / 'konfusionsmatrix.csv')
    disp = ConfusionMatrixDisplay(cm, display_labels=CLASSES)
    fig, ax = plt.subplots(figsize=(8, 7))
    disp.plot(ax=ax, cmap='Blues', xticks_rotation=35, colorbar=True)
    ax.set_title('Confusion Matrix – Testdaten')
    fig.tight_layout()
    fig.savefig(out / 'konfusionsmatrix.png', dpi=180)
    plt.close(fig)
    (out / 'classification_report.txt').write_text(classification_report(
        y_true, y_pred, labels=labels, target_names=CLASSES, zero_division=0), encoding='utf-8')
    print(json.dumps(overall, indent=2))
    return overall


def plot_history(history, out: Path):
    df = pd.DataFrame(history)
    df.to_csv(out / 'training_history.csv', index=False)
    for metric in ('loss', 'accuracy'):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(df['epoch'], df[f'train_{metric}'], label='Train')
        ax.plot(df['epoch'], df[f'val_{metric}'], label='Validation')
        ax.set_xlabel('Epoche')
        ax.set_ylabel(metric)
        ax.legend()
        ax.grid(alpha=.25)
        fig.tight_layout()
        fig.savefig(out / f'{metric}_kurve.png', dpi=180)
        plt.close(fig)
