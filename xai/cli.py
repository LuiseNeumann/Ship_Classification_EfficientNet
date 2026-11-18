"""Explain the same image and target with individual methods or a controlled comparison."""
import argparse
import hashlib
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image
from tqdm.auto import tqdm

from cnn.config import CLASSES, ROOT
from cnn.dataset import MEAN, STD
from .common import default_checkpoint, load_model, preprocess_image, save_visualization
from .gradcam.grad_cam import GradCAM
from .integrated_gradients.saliency import IntegratedGradients
from .layercam.layer_cam import LayerCAM
from .smoothgrad.saliency import SmoothGrad
from .vanilla_gradient.saliency import VanillaGradient

METHODS = {
    'gradcam': ('Grad-CAM', 'positive CAM-Evidenz'),
    'gradcam_highres': ('Grad-CAM: frühere Schicht', 'positive CAM-Evidenz'),
    'vanilla_gradient': ('Vanilla Gradient', 'absolute Sensitivität'),
    'smoothgrad': ('SmoothGrad', 'absolute gemittelte Sensitivität'),
    'integrated_gradients': ('Integrated Gradients', 'absolute Attribution zur Referenz'),
    'layercam': ('LayerCAM', 'positive räumliche CAM-Evidenz'),
}


def plan_output_layout(methods, run_name, *, xai_root=ROOT / 'xai', output_dir=None):
    """Keep each method's outputs next to its implementation; separate shared overviews."""
    if not run_name or Path(run_name).name != run_name or run_name in ('.', '..'):
        raise ValueError('run-name must be a single non-empty directory name')
    if not methods or any(key not in METHODS for key in methods):
        raise ValueError('Unknown or missing attribution method')
    comparison = len(methods) > 1
    root = Path(output_dir) if comparison and output_dir is not None else Path(xai_root)
    directories = {}
    for key in methods:
        family = 'gradcam' if key.startswith('gradcam') else key
        suffix = '_highres' if key == 'gradcam_highres' else ''
        directories[key] = (Path(output_dir) if not comparison and output_dir is not None
                            else root / family / 'results' / f'{run_name}{suffix}')
    return directories, root / 'overview' / run_name if comparison else None


def check_output_directories(directories):
    """Validate every destination before creating or writing any of them."""
    for path in directories:
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise FileExistsError(f'Output directory is not empty: {path}')


def save_comparison(image, records, output, provenance):
    for overlays, filename in ((True, 'comparison.png'), (False, 'comparison_heatmaps.png')):
        columns = min(4, len(records) + 1)
        rows = math.ceil((len(records) + 1) / columns)
        figure = Figure(figsize=(5 * columns, 4 * rows), layout='constrained')
        FigureCanvasAgg(figure)
        axes = figure.subplots(rows, columns, squeeze=False).ravel().tolist()
        axes[0].imshow(image)
        axes[0].set_title('Original')
        axes[0].axis('off')
        for ax, record in zip(axes[1:], records):
            directory = output / record.get('result_directory', record['method_key'])
            if overlays:
                with Image.open(directory / 'overlay.png') as source:
                    ax.imshow(source.convert('RGB'))
            else:
                ax.imshow(np.load(directory / 'heatmap.npy'), cmap='jet', vmin=0, vmax=1)
            shape = record['feature_map_shape']
            resolution = f'{shape[-2]} × {shape[-1]}' if shape is not None else f'{record["image_size_model"]} × {record["image_size_model"]}'
            ax.set_title(f'{record["method"]} ({resolution})\n{record["map_semantics"]}', fontsize=10)
            if record['heatmap_all_zero']:
                ax.text(.5, .5, 'Leere Karte', ha='center', color='white', transform=ax.transAxes)
            ax.axis('off')
        for ax in axes[len(records) + 1:]:
            ax.axis('off')
        figure.suptitle(f'Gleiches Bild und Modell | erklärte Klasse: {records[0]["target_class"]}\n'
                        'Jede Karte separat skaliert; unterschiedliche Bedeutungen, keine Segmentierung.')
        figure.savefig(output / filename, dpi=140)
    (output / 'comparison.json').write_text(json.dumps({
        **provenance, 'methods': records,
        'result_paths_relative_to': 'directory containing this comparison.json',
        'note': 'Qualitative comparison only; sharpness does not establish explanation faithfulness.',
    }, indent=2), encoding='utf-8')


def main(default_method='gradcam'):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--method', choices=(*METHODS, 'all'), default=default_method)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--target-class', choices=CLASSES)
    parser.add_argument('--output-dir', type=Path, help='Single method: exact output directory; all: base folder for per-method results and overview/')
    parser.add_argument('--run-name', help='Optional shared run name; defaults to image, class and timestamp')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--alpha', type=float, default=.45)
    parser.add_argument('--percentile', type=float, default=99., help='Display contrast only; 100 disables percentile clipping')
    parser.add_argument('--layer', help='CAM target module, e.g. features.8 or features.3.1')
    parser.add_argument('--samples', type=int, default=50, help='SmoothGrad sample count')
    parser.add_argument('--noise', type=float, default=.1, help='SmoothGrad sigma as a fraction of the RGB image range')
    parser.add_argument('--steps', type=int, default=256, help='Integrated Gradients integration intervals')
    parser.add_argument('--baseline', choices=('black', 'mean'), default='black', help='Integrated Gradients RGB reference')
    parser.add_argument('--batch-size', type=int, default=8, help='Attribution batches, not the training batch size')
    parser.add_argument('--seed', type=int, default=42, help='Local SmoothGrad noise seed')
    args = parser.parse_args()
    if not 0 <= args.alpha <= 1 or not 0 < args.percentile <= 100:
        parser.error('alpha must be in [0, 1] and percentile in (0, 100]')
    if min(args.samples, args.steps, args.batch_size) < 1 or not math.isfinite(args.noise) or args.noise < 0:
        parser.error('samples, steps and batch-size must be positive; noise must be finite and non-negative')
    if args.run_name is not None and (not args.run_name or Path(args.run_name).name != args.run_name or args.run_name in ('.', '..')):
        parser.error('run-name must be a single non-empty directory name')
    if args.output_dir is not None and args.output_dir.exists() and not args.output_dir.is_dir():
        parser.error(f'Output path is not a directory: {args.output_dir}')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable; use --device cpu')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    checkpoint = args.checkpoint if args.checkpoint is not None else default_checkpoint()
    model, config, classes = load_model(checkpoint, device)
    with Image.open(args.image) as source:
        image = source.convert('RGB')
    image_size = config.get('image_size', 224)
    tensor = preprocess_image(image, image_size).to(device)
    with torch.no_grad():
        original_logits = model(tensor)
    target = int(original_logits[0].argmax()) if args.target_class is None else classes.index(args.target_class)
    methods = list(METHODS) if args.method == 'all' else [args.method]
    run_name = args.run_name or f'{args.image.stem}_{classes[target]}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    directories, overview = plan_output_layout(methods, run_name, output_dir=args.output_dir)
    destinations = [*directories.values(), *([overview] if overview is not None else [])]
    try:
        check_output_directories(destinations)
    except FileExistsError as error:
        parser.error(str(error))
    for directory in destinations:
        directory.mkdir(parents=True, exist_ok=True)
    provenance = {
        'image': str(args.image.resolve()), 'checkpoint': str(checkpoint.resolve()),
        'image_sha256': hashlib.sha256(args.image.read_bytes()).hexdigest(),
        'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'device': str(device), 'image_size_model': image_size,
        'normalization_mean': MEAN, 'normalization_std': STD,
    }
    records = []
    for key in tqdm(methods, desc='XAI-Methoden', unit='Methode'):
        start = time.perf_counter()
        layer_name = None
        if key in ('gradcam', 'gradcam_highres', 'layercam'):
            layer_name = args.layer or ('features.8' if key == 'gradcam' else 'features.3.1')
            try:
                layer = model.get_submodule(layer_name)
            except AttributeError:
                parser.error(f'Unknown target layer: {layer_name}')
            algorithm = LayerCAM if key == 'layercam' else GradCAM
            with algorithm(model, layer) as explainer:
                result = explainer.generate(tensor, target)
        elif key == 'vanilla_gradient':
            result = VanillaGradient(model, MEAN, STD).generate(tensor, target)
        elif key == 'smoothgrad':
            result = SmoothGrad(model, MEAN, STD, samples=args.samples, noise_fraction=args.noise,
                                seed=args.seed, batch_size=args.batch_size).generate(tensor, target)
        else:
            baseline = None
            if args.baseline == 'mean':
                baseline = tensor.new_tensor(MEAN).view(1, 3, 1, 1).expand_as(tensor)
            result = IntegratedGradients(model, MEAN, STD, steps=args.steps,
                                         batch_size=args.batch_size).generate(tensor, target, baseline)
            result.details['baseline'] = args.baseline
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        directory = directories[key]
        record = save_visualization(image, result, classes, directory, {
            **provenance, 'method_key': key, 'method': METHODS[key][0],
            'map_semantics': METHODS[key][1], 'target_layer': layer_name,
            'runtime_seconds': elapsed,
        }, alpha=args.alpha, percentile=args.percentile)
        records.append({**record, 'result_directory': os.path.relpath(directory, overview)}
                       if overview is not None else record)
        relative_error = record['details'].get('completeness_relative_error')
        if relative_error is not None and relative_error > .05:
            tqdm.write(f'Warning: IG completeness error {relative_error:.1%}; consider more --steps.')
        if record['heatmap_all_zero']:
            tqdm.write(f'{key}: empty map, explicitly marked in the figure.')
    if overview is not None:
        save_comparison(image, records, overview, {**provenance, 'run_name': run_name})
    print('Checkpoint:', checkpoint)
    print('Predicted class:', classes[int(original_logits[0].argmax())])
    print('Explained class:', classes[target])
    if overview is not None:
        for key, directory in directories.items():
            print(f'{key}:', directory.resolve())
        print('Shared overview:', overview.resolve())
    else:
        print('Outputs:', directories[methods[0]].resolve())


if __name__ == '__main__':
    main()
