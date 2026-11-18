"""Grad-CAM using class-logit gradients at a convolutional feature map."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class GradCAMResult:
    heatmap: torch.Tensor  # normalized H x W map on CPU
    logits: torch.Tensor  # unnormalized class scores on CPU
    target_index: int
    feature_map_shape: tuple

    @property
    def predicted_index(self):
        return int(self.logits.argmax().item())


class GradCAM:
    """Explain one image at a time without modifying model weights or parameter gradients.

    Use as a context manager to remove the forward hook automatically. Gradients
    are taken from the selected class logit, not from its softmax probability.
    A forward hook plus autograd.grad avoids backward-hook/in-place conflicts.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self._activation = None
        self._active = False
        self._handle = target_layer.register_forward_hook(self._capture_activation)

    def _capture_activation(self, module, inputs, output):
        if self._active:
            self._activation = output

    def _compute_cam(self, gradients, activation):
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        return torch.relu((weights * activation).sum(dim=1, keepdim=True))

    def generate(self, image: torch.Tensor, target_index=None):
        if self._handle is None:
            raise RuntimeError('This GradCAM instance is closed')
        if image.ndim != 4 or image.shape[0] != 1:
            raise ValueError('Grad-CAM expects one image with shape [1, channels, height, width]')
        if not image.is_floating_point():
            raise ValueError('Grad-CAM input must be a floating-point tensor')
        modes = [(module, module.training) for module in self.model.modules()]
        self.model.eval()
        self._activation = None
        self._active = True
        try:
            with torch.enable_grad():
                # Input gradients also allow explanations when the backbone is frozen.
                x = image.detach().clone().requires_grad_(True)
                logits = self.model(x)
                if logits.ndim != 2 or logits.shape[0] != 1:
                    raise ValueError('The model must return class logits with shape [1, classes]')
                index = int(logits[0].argmax().item()) if target_index is None else target_index
                if not isinstance(index, int) or not 0 <= index < logits.shape[1]:
                    raise ValueError(f'Target class index must be between 0 and {logits.shape[1] - 1}')
                activation = self._activation
                if not isinstance(activation, torch.Tensor) or activation.ndim != 4:
                    raise ValueError('The target layer must produce a convolutional feature map [N, C, H, W]')
                gradients, = torch.autograd.grad(logits[0, index], activation)
                cam = self._compute_cam(gradients, activation.detach())
                cam = F.interpolate(cam, size=x.shape[-2:], mode='bilinear', align_corners=False)
                cam = cam[0, 0].detach()
                if not torch.isfinite(cam).all() or not torch.isfinite(logits).all():
                    raise ValueError('The model produced non-finite scores or a non-finite Grad-CAM map')
                cam = cam - cam.min()
                maximum = cam.max()
                cam = cam / maximum if maximum.item() > 0 else torch.zeros_like(cam)
                return GradCAMResult(cam.cpu(), logits[0].detach().cpu(), index, tuple(activation.shape))
        finally:
            self._active = False
            self._activation = None
            for module, training in modes:
                module.training = training

    def close(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._activation = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
