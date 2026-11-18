"""LayerCAM: keep spatial gradient weights instead of globally averaging them."""
import torch

from ..gradcam.grad_cam import GradCAM


class LayerCAM(GradCAM):
    def _compute_cam(self, gradients, activation):
        return torch.relu((torch.relu(gradients) * activation).sum(dim=1, keepdim=True))
