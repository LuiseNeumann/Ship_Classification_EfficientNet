"""Integrate RGB gradients on a straight baseline-to-image path, using trapezoids."""
import torch

from ..common import attribution_context
from ..input_gradients import InputGradientBase


class IntegratedGradients(InputGradientBase):
    def __init__(self, model, mean=None, std=None, *, steps=256, batch_size=8):
        super().__init__(model, mean, std)
        if steps < 1 or batch_size < 1:
            raise ValueError('steps and batch_size must be positive')
        self.steps = steps
        self.batch_size = batch_size

    def generate(self, image, target_index=None, baseline=None):
        with attribution_context(self.model):
            rgb, logits, index = self.prepare(image, target_index)
            reference = torch.zeros_like(rgb) if baseline is None else baseline.detach().to(rgb).clone()
            if reference.shape != rgb.shape or not torch.isfinite(reference).all():
                raise ValueError('Baseline must be finite, in RGB space, and match the image shape')
            difference = rgb - reference
            alphas = torch.linspace(0, 1, self.steps + 1, device=rgb.device, dtype=rgb.dtype)
            integral = torch.zeros_like(rgb)
            for start in range(0, len(alphas), self.batch_size):
                alpha = alphas[start:start + self.batch_size]
                points = reference + alpha.view(-1, 1, 1, 1) * difference
                gradients = self.gradients(points, index)
                weights = torch.ones(len(alpha), device=rgb.device, dtype=rgb.dtype)
                if start == 0:
                    weights[0] = .5
                if start + len(alpha) == len(alphas):
                    weights[-1] = .5
                integral += (gradients * weights.view(-1, 1, 1, 1)).sum(dim=0, keepdim=True)
            attribution = difference * integral / self.steps
            reference_score = float(self.scores(reference)[0, index])
            score_difference = float(logits[0, index]) - reference_score
            attribution_sum = float(attribution.sum())
            delta = attribution_sum - score_difference
            return self.result(attribution, logits, index, reduction='sum', details={
                'steps': self.steps, 'batch_size': self.batch_size, 'integration': 'trapezoidal',
                'baseline_target_logit': reference_score,
                'input_target_logit': float(logits[0, index]),
                'score_difference': score_difference, 'signed_attribution_sum': attribution_sum,
                'completeness_delta': delta,
                'completeness_relative_error': abs(delta / score_difference) if abs(score_difference) > 1e-8 else None,
                'aggregation': 'sum of absolute integrated attributions across RGB channels',
                'baseline_min_rgb': float(reference.min()), 'baseline_max_rgb': float(reference.max()),
            })
