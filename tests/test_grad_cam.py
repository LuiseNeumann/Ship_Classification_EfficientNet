import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch import nn

from cnn.config import CLASSES
from cnn.dataset import MEAN, STD
from xai.common import default_checkpoint, load_model, preprocess_image, save_visualization
from xai.gradcam.grad_cam import GradCAM


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(2, 2, 1, bias=False), nn.ReLU(inplace=True))
        self.classifier = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.features[0].weight.copy_(torch.eye(2).reshape(2, 2, 1, 1))
            self.classifier.weight.copy_(torch.eye(2))

    def forward(self, x):
        return self.classifier(self.features(x).mean(dim=(2, 3)))


class GradCAMTests(unittest.TestCase):
    def setUp(self):
        self.model = TinyClassifier()
        self.image = torch.tensor([[[[1., 0.], [0., 0.]], [[0., 0.], [0., 2.]]]])

    def test_predicted_class_and_explicit_class_have_different_localizations(self):
        with GradCAM(self.model, self.model.features) as cam:
            predicted = cam.generate(self.image)
            other = cam.generate(self.image, target_index=0)
        self.assertEqual(predicted.predicted_index, 1)
        self.assertEqual(predicted.target_index, 1)
        self.assertEqual(predicted.heatmap.argmax().item(), 3)
        self.assertEqual(other.target_index, 0)
        self.assertEqual(other.heatmap.argmax().item(), 0)
        self.assertEqual(tuple(predicted.heatmap.shape), (2, 2))
        self.assertEqual(predicted.feature_map_shape, (1, 2, 2, 2))
        self.assertEqual(predicted.heatmap.min().item(), 0)
        self.assertEqual(predicted.heatmap.max().item(), 1)

    def test_frozen_model_and_no_grad_context_are_supported(self):
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        with torch.no_grad(), GradCAM(self.model, self.model.features) as cam:
            result = cam.generate(self.image)
        self.assertEqual(result.heatmap.max().item(), 1)
        self.assertFalse(self.image.requires_grad)

    def test_model_modes_weights_and_existing_gradients_are_preserved(self):
        self.model.train()
        self.model.features.eval()  # intentionally mixed training states
        modes = [module.training for module in self.model.modules()]
        state = {name: value.clone() for name, value in self.model.state_dict().items()}
        for parameter in self.model.parameters():
            parameter.grad = torch.ones_like(parameter)
        with GradCAM(self.model, self.model.features) as cam:
            cam.generate(self.image)
        self.assertEqual(modes, [module.training for module in self.model.modules()])
        for name, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(value, state[name]))
        for parameter in self.model.parameters():
            self.assertTrue(torch.equal(parameter.grad, torch.ones_like(parameter)))

    def test_zero_map_is_finite(self):
        with torch.no_grad():
            self.model.classifier.weight.zero_()
        with GradCAM(self.model, self.model.features) as cam:
            result = cam.generate(self.image)
        self.assertTrue(torch.isfinite(result.heatmap).all())
        self.assertEqual(result.heatmap.count_nonzero().item(), 0)

    def test_negative_class_evidence_is_removed_by_relu(self):
        with torch.no_grad():
            self.model.classifier.weight.neg_()
        with GradCAM(self.model, self.model.features) as cam:
            result = cam.generate(self.image, target_index=0)
        self.assertEqual(result.heatmap.count_nonzero().item(), 0)

    def test_invalid_input_and_class_index_are_rejected_and_hooks_are_removed(self):
        hooks_before = len(self.model.features._forward_hooks)
        with GradCAM(self.model, self.model.features) as cam:
            with self.assertRaises(ValueError):
                cam.generate(self.image.repeat(2, 1, 1, 1))
            with self.assertRaises(ValueError):
                cam.generate(self.image, target_index=2)
            with self.assertRaises(ValueError):
                cam.generate(self.image, target_index=-1)
        self.assertEqual(len(self.model.features._forward_hooks), hooks_before)
        with self.assertRaises(RuntimeError):
            cam.generate(self.image)


class VisualizationTests(unittest.TestCase):
    def test_preprocessing_uses_rgb_and_imagenet_normalization(self):
        tensor = preprocess_image(Image.new('RGB', (8, 4), (255, 0, 0)), 16)
        self.assertEqual(tuple(tensor.shape), (1, 3, 16, 16))
        expected = (torch.tensor([1., 0., 0.]) - torch.tensor(MEAN)) / torch.tensor(STD)
        self.assertTrue(torch.allclose(tensor[0, :, 0, 0], expected))

    def test_default_checkpoint_prefers_selected_run_and_does_not_silently_fall_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / 'models/best_efficientnet_b2.pt'
            original.parent.mkdir()
            original.touch()
            self.assertEqual(default_checkpoint(root), original)
            selection = root / 'auswertung/results/ablation/selection.json'
            selection.parent.mkdir(parents=True)
            selection.write_text(json.dumps({'selected_run': 'selected'}))
            with self.assertRaises(FileNotFoundError):
                default_checkpoint(root)
            selected = selection.parent / 'selected/best_efficientnet_b2.pt'
            selected.parent.mkdir()
            selected.touch()
            self.assertEqual(default_checkpoint(root), selected)
            selection.write_text(json.dumps({'selected_run': '../escape'}))
            with self.assertRaises(ValueError):
                default_checkpoint(root)

    def test_visualizations_and_metadata_are_saved_without_overwriting(self):
        model = TinyClassifier()
        image = torch.tensor([[[[1., 0.], [0., 0.]], [[0., 0.], [0., 2.]]]])
        with GradCAM(model, model.features) as cam:
            result = cam.generate(image)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'visualization'
            original = Image.new('RGB', (20, 10), (100, 150, 200))
            metadata = save_visualization(original, result, ('first', 'second'), output, {'checkpoint': 'example.pt'})
            for name in ('original.png', 'heatmap.png', 'overlay.png', 'grad_cam.png', 'heatmap.npy', 'prediction.json'):
                self.assertTrue((output / name).is_file())
            with Image.open(output / 'overlay.png') as overlay:
                self.assertEqual(overlay.size, original.size)
            self.assertEqual(np.load(output / 'heatmap.npy').shape, (10, 20))
            self.assertEqual(metadata['predicted_class'], 'second')
            self.assertEqual(metadata['target_class'], 'second')
            self.assertFalse(metadata['heatmap_all_zero'])
            saved = json.loads((output / 'prediction.json').read_text())
            self.assertAlmostEqual(sum(saved['softmax_scores'].values()), 1, delta=1e-6)
            with self.assertRaises(FileExistsError):
                save_visualization(original, result, ('first', 'second'), output, {})

    def test_loading_checkpoint_does_not_request_pretrained_weights(self):
        model = TinyClassifier()
        model.classifier = nn.Linear(2, len(CLASSES), bias=False)
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / 'checkpoint.pt'
            torch.save({'classes': CLASSES, 'config': {'dropout': .5, 'image_size': 224},
                        'state_dict': model.state_dict()}, checkpoint)
            with patch('xai.common.create_model', return_value=model) as create:
                loaded, config, classes = load_model(checkpoint, torch.device('cpu'))
            create.assert_called_once_with(5, dropout=.5, pretrained=False, freeze_backbone=False)
            self.assertFalse(loaded.training)
            self.assertEqual(config['image_size'], 224)
            self.assertEqual(classes, CLASSES)


if __name__ == '__main__':
    unittest.main()
