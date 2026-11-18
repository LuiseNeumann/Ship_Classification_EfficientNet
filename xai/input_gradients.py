"""Shared input-space differentiation, including the RGB normalization chain rule."""
import torch

from .common import AttributionResult, normalize_map, resolve_target, validate_image


class InputGradientBase:
    def __init__(self, model, mean=None, std=None):
        if (mean is None) != (std is None):
            raise ValueError('Provide both mean and std, or neither')
        self.model = model
        self.mean = mean
        self.std = std

    def _stats(self, image):
        channels = image.shape[1]
        mean = image.new_tensor(self.mean if self.mean is not None else [0.] * channels).view(1, -1, 1, 1)
        std = image.new_tensor(self.std if self.std is not None else [1.] * channels).view(1, -1, 1, 1)
        if mean.shape[1] != channels or std.shape[1] != channels or (std <= 0).any():
            raise ValueError('Normalization must match the input channels and have positive std')
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
            raise ValueError('Normalization must be finite')
        return mean, std

    def raw_input(self, image):
        validate_image(image)
        mean, std = self._stats(image)
        return (image.detach() * std + mean).clone()

    def model_input(self, rgb):
        mean, std = self._stats(rgb)
        return (rgb - mean) / std

    def scores(self, rgb):
        with torch.no_grad():
            return self.model(self.model_input(rgb)).detach()

    def gradients(self, rgb, index):
        pixels = rgb.detach().clone().requires_grad_(True)
        logits = self.model(self.model_input(pixels))
        gradients, = torch.autograd.grad(logits[:, index].sum(), pixels)
        if not torch.isfinite(gradients).all():
            raise ValueError('Non-finite input gradients')
        return gradients.detach()

    def prepare(self, image, target_index):
        rgb = self.raw_input(image)
        logits = self.scores(rgb)
        return rgb, logits, resolve_target(logits, target_index)

    def result(self, attribution, logits, index, *, reduction='max', details=None):
        magnitude = attribution.detach().abs()
        saliency = magnitude.amax(dim=1) if reduction == 'max' else magnitude.sum(dim=1)
        return AttributionResult(normalize_map(saliency[0]), logits[0].cpu(), index,
                                 raw_attribution=attribution[0].detach().cpu(), details=details or {})
