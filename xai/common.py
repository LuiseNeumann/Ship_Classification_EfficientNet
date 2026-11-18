"""Shared checkpoint loading, model-safe attribution context and visualization."""
import json
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image
from torchvision import transforms

from cnn.config import CLASSES, ROOT
from cnn.dataset import MEAN, STD
from cnn.model import create_model


@dataclass
class AttributionResult:
    heatmap: torch.Tensor
    logits: torch.Tensor
    target_index: int
    feature_map_shape: tuple | None = None
    raw_attribution: torch.Tensor | None = None
    details: dict = field(default_factory=dict)

    @property
    def predicted_index(self):
        return int(self.logits.argmax().item())


def validate_image(image):
    if image.ndim != 4 or image.shape[0] != 1 or not image.is_floating_point():
        raise ValueError('Expected one floating-point image [1, channels, height, width]')
    if not torch.isfinite(image).all():
        raise ValueError('Input contains non-finite values')


def resolve_target(logits, target_index):
    if logits.ndim != 2 or logits.shape[0] != 1 or not torch.isfinite(logits).all():
        raise ValueError('Expected finite class logits [1, classes]')
    index = int(logits[0].argmax()) if target_index is None else target_index
    if not isinstance(index, int) or not 0 <= index < logits.shape[1]:
        raise ValueError('Invalid target class index')
    return index


def normalize_map(values):
    values = values.detach()
    if not torch.isfinite(values).all() or (values < 0).any():
        raise ValueError('Expected finite non-negative saliency values')
    maximum = values.max()
    return (values / maximum if maximum.item() > 0 else torch.zeros_like(values)).cpu()


@contextmanager
def attribution_context(model):
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        with torch.inference_mode(False), torch.enable_grad():
            yield
    finally:
        for module, training in modes:
            module.training = training


def default_checkpoint(root=ROOT):
    selection_path = root / 'auswertung/results/ablation/selection.json'
    if selection_path.is_file():
        selected = json.loads(selection_path.read_text(encoding='utf-8'))['selected_run']
        if not isinstance(selected, str) or not selected or Path(selected).name != selected or selected in ('.', '..'):
            raise ValueError('Invalid selected run name in selection.json')
        checkpoint = selection_path.parent / selected / 'best_efficientnet_b2.pt'
    else:
        checkpoint = root / 'models/best_efficientnet_b2.pt'
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint}. Specify --checkpoint explicitly.')
    return checkpoint


def load_model(checkpoint, device):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    classes = tuple(saved['classes'])
    if classes != CLASSES:
        raise ValueError('Checkpoint class order does not match cnn.config.CLASSES')
    config = saved['config']
    # The checkpoint contains all weights; no ImageNet download or training is needed.
    model = create_model(len(classes), dropout=config.get('dropout', .5), pretrained=False,
                         freeze_backbone=config.get('freeze_backbone', False))
    model.load_state_dict(saved['state_dict'])
    return model.to(device).eval(), config, classes


def preprocess_image(image, image_size):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])(image.convert('RGB')).unsqueeze(0)


def save_visualization(image, result, classes, output, metadata, alpha=.45, percentile=100):
    if not 0 <= alpha <= 1 or not 0 < percentile <= 100:
        raise ValueError('alpha must be in [0, 1] and percentile in (0, 100]')
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f'Output directory is not empty: {output}')
    output.mkdir(parents=True, exist_ok=True)
    # Contrast clipping is display-only; signed, unscaled input attributions are saved separately.
    unscaled = result.heatmap.numpy()
    scale = float(np.percentile(unscaled, percentile))
    if scale <= 0:
        scale = float(unscaled.max())
    display_map = np.clip(unscaled / scale, 0, 1) if scale > 0 else np.zeros_like(unscaled)
    heatmap_image = Image.fromarray(display_map).resize(image.size, Image.Resampling.BILINEAR)
    heatmap = np.clip(np.asarray(heatmap_image, dtype=np.float32), 0, 1)
    colors = colormaps['jet'](heatmap)[..., :3]
    original = np.asarray(image.convert('RGB'), dtype=np.float32) / 255
    overlay = np.clip((1 - alpha) * original + alpha * colors, 0, 1)
    empty = not bool(heatmap.any())
    if empty:
        overlay = original
    image.save(output / 'original.png')
    Image.fromarray(np.rint(colors * 255).astype(np.uint8)).save(output / 'heatmap.png')
    Image.fromarray(np.rint(overlay * 255).astype(np.uint8)).save(output / 'overlay.png')
    np.save(output / 'heatmap.npy', heatmap)
    attribution = getattr(result, 'raw_attribution', None)
    if attribution is not None:
        np.save(output / 'attribution.npy', attribution.numpy())

    probabilities = result.logits.softmax(dim=0).tolist()
    predicted = classes[result.predicted_index]
    target = classes[result.target_index]
    method = metadata.get('method', 'Grad-CAM')
    key = metadata.get('method_key', 'gradcam')
    if not key or Path(key).name != key or key in ('.', '..'):
        raise ValueError('Invalid method key')
    overview_file = 'grad_cam.png' if key in ('gradcam', 'gradcam_highres') else f'{key}.png'
    figure = Figure(figsize=(15, 5), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 3)
    axes[0].imshow(image)
    mapped = axes[1].imshow(heatmap, cmap='jet', vmin=0, vmax=1)
    axes[2].imshow(overlay)
    for ax, title in zip(axes, ('Original', method, 'Overlay')):
        ax.set_title(title)
        ax.axis('off')
    if empty:
        axes[1].text(.5, .5, 'Leere Karte', color='white', ha='center', transform=axes[1].transAxes)
    figure.colorbar(mapped, ax=axes[1], shrink=.7, label='Relative Intensität')
    figure.suptitle(f'{method} | Vorhersage: {predicted} ({probabilities[result.predicted_index]:.2%} Softmax) | '
                    f'Erklärte Klasse: {target}')
    figure.savefig(output / overview_file, dpi=160)
    metadata.update({
        'method': method,
        'predicted_class': predicted,
        'target_class': target,
        'softmax_scores': dict(zip(classes, probabilities)),
        'feature_map_shape': result.feature_map_shape,
        'original_size_wh': image.size,
        'alpha': alpha,
        'heatmap_all_zero': empty,
        'display_percentile': percentile,
        'display_scale': scale,
        'overview_file': overview_file,
        'details': getattr(result, 'details', {}),
        'interpretation': 'Individually scaled explanation, not a segmentation, calibrated probability or causal proof. See map_semantics.',
    })
    (output / 'prediction.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return metadata
