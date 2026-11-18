"""Average signed gradients over Gaussian-perturbed copies, then visualize magnitude."""
import math

import torch

from ..common import attribution_context
from ..input_gradients import InputGradientBase


class SmoothGrad(InputGradientBase):
    def __init__(self, model, mean=None, std=None, *, samples=50, noise_fraction=.1, seed=42, batch_size=8):
        super().__init__(model, mean, std)
        if samples < 1 or batch_size < 1 or not math.isfinite(noise_fraction) or noise_fraction < 0:
            raise ValueError('Positive sample count and batch size, and finite non-negative noise are required')
        self.samples = samples
        self.noise_fraction = noise_fraction
        self.seed = seed
        self.batch_size = batch_size

    def generate(self, image, target_index=None):
        with attribution_context(self.model):
            rgb, logits, index = self.prepare(image, target_index)
            sigma = self.noise_fraction * float(rgb.max() - rgb.min())
            generator = torch.Generator(device=rgb.device).manual_seed(self.seed)
            total = torch.zeros_like(rgb)
            for start in range(0, self.samples, self.batch_size):
                count = min(self.batch_size, self.samples - start)
                noise = torch.randn((count, *rgb.shape[1:]), generator=generator,
                                    device=rgb.device, dtype=rgb.dtype) * sigma
                total += self.gradients(rgb + noise, index).sum(dim=0, keepdim=True)
            return self.result(total / self.samples, logits, index, details={
                'samples': self.samples, 'noise_fraction': self.noise_fraction,
                'noise_sigma_rgb': sigma, 'seed': self.seed, 'batch_size': self.batch_size,
                'noise_clipped': False, 'target_fixed_to_original_image': True,
                'aggregation': 'mean signed gradients, then maximum absolute RGB channel',
            })
