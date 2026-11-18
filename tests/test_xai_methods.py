import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from xai.cli import check_output_directories, plan_output_layout, save_comparison
from xai.common import AttributionResult, save_visualization
from xai.gradcam.grad_cam import GradCAM
from xai.integrated_gradients.saliency import IntegratedGradients
from xai.layercam.layer_cam import LayerCAM
from xai.smoothgrad.saliency import SmoothGrad
from xai.vanilla_gradient.saliency import VanillaGradient


class SpatialModel(nn.Module):
    def __init__(self, weights, power=1):
        super().__init__()
        self.features = nn.Identity()
        self.weights = nn.Parameter(weights)
        self.power = power

    def forward(self, x):
        values = self.features(x).pow(self.power)
        return (values.unsqueeze(1) * self.weights.unsqueeze(0)).sum(dim=(2, 3, 4))


class InputAttributionTests(unittest.TestCase):
    def setUp(self):
        self.weights = torch.tensor([
            [[[1., -2.], [0., 0.]], [[0., 0.], [1., 0.]], [[0., 0.], [0., 0.]]],
            [[[0., 0.], [0., 3.]], [[0., 1.], [0., 0.]], [[0., 0.], [0., -1.]]],
        ])
        self.image = torch.tensor([[[[.2, .4], [.6, .8]], [[.1, .3], [.5, .7]], [[.3, .4], [.5, .6]]]])
        self.model = SpatialModel(self.weights.clone())

    def test_vanilla_matches_exact_linear_gradient_and_is_class_specific(self):
        first = VanillaGradient(self.model).generate(self.image, 0)
        second = VanillaGradient(self.model).generate(self.image, 1)
        self.assertTrue(torch.equal(first.raw_attribution, self.weights[0]))
        self.assertTrue(torch.equal(second.raw_attribution, self.weights[1]))
        expected = self.weights[0].abs().amax(dim=0)
        self.assertTrue(torch.equal(first.heatmap, expected / expected.max()))
        self.assertFalse(torch.equal(first.heatmap, second.heatmap))

    def test_rgb_normalization_chain_rule_is_included(self):
        mean, std = (.1, .2, .3), (.2, .3, .4)
        mean_tensor = torch.tensor(mean).view(1, 3, 1, 1)
        std_tensor = torch.tensor(std).view(1, 3, 1, 1)
        normalized = (self.image - mean_tensor) / std_tensor
        result = VanillaGradient(self.model, mean, std).generate(normalized, 0)
        self.assertTrue(torch.allclose(result.raw_attribution, self.weights[0] / std_tensor[0]))

    def test_smoothgrad_zero_noise_equals_vanilla(self):
        vanilla = VanillaGradient(self.model).generate(self.image, 0)
        smooth = SmoothGrad(self.model, samples=5, noise_fraction=0, batch_size=2).generate(self.image, 0)
        self.assertTrue(torch.equal(vanilla.raw_attribution, smooth.raw_attribution))

    def test_smoothgrad_matches_average_analytic_gradients_and_preserves_global_rng(self):
        model = SpatialModel(self.weights.clone(), power=3)
        state = torch.random.get_rng_state().clone()
        result = SmoothGrad(model, samples=8, noise_fraction=.1, seed=13, batch_size=8).generate(self.image, 0)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        generator = torch.Generator().manual_seed(13)
        sigma = .1 * float(self.image.max() - self.image.min())
        noise = torch.randn((8, 3, 2, 2), generator=generator) * sigma
        expected = (3 * self.weights[0] * (self.image + noise).square()).mean(dim=0)
        self.assertTrue(torch.allclose(result.raw_attribution, expected, atol=1e-6))
        repeated = SmoothGrad(model, samples=8, noise_fraction=.1, seed=13, batch_size=8).generate(self.image, 0)
        self.assertTrue(torch.equal(result.raw_attribution, repeated.raw_attribution))

    def test_integrated_gradients_linear_attributions_and_completeness(self):
        result = IntegratedGradients(self.model, steps=7, batch_size=3).generate(self.image, 0)
        self.assertTrue(torch.allclose(result.raw_attribution, self.image[0] * self.weights[0], atol=1e-6))
        self.assertAlmostEqual(result.details['completeness_delta'], 0, places=6)

    def test_integrated_gradients_nonlinear_model_and_nonzero_baseline(self):
        model = SpatialModel(self.weights.clone(), power=2)
        baseline = torch.full_like(self.image, .1)
        result = IntegratedGradients(model, steps=6, batch_size=4).generate(self.image, 1, baseline)
        expected = self.weights[1] * (self.image[0].square() - baseline[0].square())
        self.assertTrue(torch.allclose(result.raw_attribution, expected, atol=1e-6))
        self.assertAlmostEqual(result.details['completeness_delta'], 0, places=6)

    def test_equal_baseline_and_zero_gradients_are_finite(self):
        result = IntegratedGradients(self.model, steps=3).generate(self.image, 0, self.image)
        self.assertEqual(result.raw_attribution.count_nonzero().item(), 0)
        self.assertEqual(result.heatmap.count_nonzero().item(), 0)
        self.assertIsNone(result.details['completeness_relative_error'])
        model = SpatialModel(torch.zeros_like(self.weights))
        for algorithm in (VanillaGradient(model), SmoothGrad(model, samples=2), IntegratedGradients(model, steps=2)):
            result = algorithm.generate(self.image, 0)
            self.assertTrue(torch.isfinite(result.heatmap).all())
            self.assertEqual(result.heatmap.count_nonzero().item(), 0)

    def test_model_state_and_gradients_are_preserved_even_in_inference_mode(self):
        self.model.train()
        self.model.features.eval()
        modes = [module.training for module in self.model.modules()]
        weights = self.model.weights.detach().clone()
        self.model.weights.grad = torch.ones_like(weights)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        for algorithm in (VanillaGradient(self.model), SmoothGrad(self.model, samples=2),
                          IntegratedGradients(self.model, steps=2)):
            with torch.inference_mode():
                result = algorithm.generate(self.image, 0)
            self.assertTrue(torch.isfinite(result.heatmap).all())
            self.assertTrue(torch.equal(self.model.weights, weights))
            self.assertTrue(torch.equal(self.model.weights.grad, torch.ones_like(weights)))
            self.assertEqual(modes, [module.training for module in self.model.modules()])

    def test_invalid_settings_and_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            SmoothGrad(self.model, samples=0)
        with self.assertRaises(ValueError):
            SmoothGrad(self.model, noise_fraction=float('nan'))
        with self.assertRaises(ValueError):
            IntegratedGradients(self.model, steps=0)
        with self.assertRaises(ValueError):
            VanillaGradient(self.model, mean=(0, 0, 0))
        with self.assertRaises(ValueError):
            VanillaGradient(self.model).generate(self.image, 2)
        with self.assertRaises(ValueError):
            IntegratedGradients(self.model, steps=2).generate(self.image, 0, torch.zeros(1, 1, 1, 1))


class LayerCAMTests(unittest.TestCase):
    def test_layercam_uses_positive_spatial_gradients_not_global_means(self):
        weights = torch.tensor([[[[2., -2.], [0., 0.]]], [[[0., 0.], [-1., 1.]]]])
        model = SpatialModel(weights)
        image = torch.ones(1, 1, 2, 2)
        with GradCAM(model, model.features) as gradcam, LayerCAM(model, model.features) as layercam:
            coarse = gradcam.generate(image, 0)
            spatial = layercam.generate(image, 0)
        self.assertEqual(coarse.heatmap.count_nonzero().item(), 0)
        self.assertTrue(torch.equal(spatial.heatmap, torch.tensor([[1., 0.], [0., 0.]])))
        self.assertEqual(len(model.features._forward_hooks), 0)


class ComparisonOutputTests(unittest.TestCase):
    def test_default_layout_keeps_outputs_in_their_method_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'xai'
            directories, overview = plan_output_layout(
                ['gradcam', 'gradcam_highres', 'layercam', 'vanilla_gradient'], 'run', xai_root=root)
            self.assertEqual(directories['gradcam'], root / 'gradcam/results/run')
            self.assertEqual(directories['gradcam_highres'], root / 'gradcam/results/run_highres')
            self.assertEqual(directories['layercam'], root / 'layercam/results/run')
            self.assertEqual(directories['vanilla_gradient'], root / 'vanilla_gradient/results/run')
            self.assertEqual(overview, root / 'overview/run')
            self.assertFalse(root.exists())

    def test_custom_directory_is_a_comparison_base_but_an_exact_single_method_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'custom'
            directories, overview = plan_output_layout(['gradcam', 'layercam'], 'run', output_dir=output)
            self.assertEqual(directories['layercam'], output / 'layercam/results/run')
            self.assertEqual(overview, output / 'overview/run')
            single, overview = plan_output_layout(['layercam'], 'run', output_dir=output)
            self.assertEqual(single['layercam'], output)
            self.assertIsNone(overview)

    def test_invalid_run_names_and_existing_results_are_rejected_without_writing(self):
        for name in ('', '..', 'nested/run'):
            with self.assertRaises(ValueError):
                plan_output_layout(['gradcam'], name)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            existing = output / 'existing'
            existing.mkdir()
            (existing / 'keep.txt').write_text('keep')
            untouched = output / 'not_created'
            with self.assertRaises(FileExistsError):
                check_output_directories([untouched, existing])
            self.assertFalse(untouched.exists())
            self.assertEqual((existing / 'keep.txt').read_text(), 'keep')

    def test_clipping_only_changes_display_and_comparison_files_are_saved(self):
        result = AttributionResult(torch.tensor([[0., .1], [.2, 1.]]), torch.tensor([2., 0.]), 0,
                                   raw_attribution=torch.tensor([[[-1., 2.], [3., -4.]]]))
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            record = save_visualization(Image.new('RGB', (12, 8)), result, ('first', 'second'),
                                        output / 'vanilla_gradient', {
                                            'method_key': 'vanilla_gradient', 'method': 'Vanilla Gradient',
                                            'map_semantics': 'absolute Sensitivität', 'image_size_model': 2,
                                        }, percentile=90)
            self.assertTrue(np.array_equal(np.load(output / 'vanilla_gradient/attribution.npy'),
                                           result.raw_attribution.numpy()))
            self.assertEqual(record['display_percentile'], 90)
            save_comparison(Image.new('RGB', (12, 8)), [record], output, {'checkpoint': 'example.pt'})
            self.assertTrue((output / 'comparison.png').is_file())
            self.assertTrue((output / 'comparison_heatmaps.png').is_file())
            saved = json.loads((output / 'comparison.json').read_text())
            self.assertEqual(saved['methods'][0]['target_class'], 'first')

    def test_shared_overview_can_read_separate_method_result_directories(self):
        result = AttributionResult(torch.tensor([[0., .1], [.2, 1.]]), torch.tensor([2., 0.]), 0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directories, overview = plan_output_layout(['gradcam', 'layercam'], 'run', xai_root=root)
            overview.mkdir(parents=True)
            records = []
            for key, directory in directories.items():
                record = save_visualization(Image.new('RGB', (12, 8)), result, ('first', 'second'), directory, {
                    'method_key': key, 'method': key, 'map_semantics': 'positive CAM-Evidenz', 'image_size_model': 2,
                })
                relative = f'../../{key}/results/run'
                records.append({**record, 'result_directory': relative})
            save_comparison(Image.new('RGB', (12, 8)), records, overview, {})
            saved = json.loads((overview / 'comparison.json').read_text())
            for record in saved['methods']:
                self.assertTrue((overview / record['result_directory'] / 'prediction.json').is_file())
            self.assertTrue((overview / 'comparison.png').is_file())


if __name__ == '__main__':
    unittest.main()
