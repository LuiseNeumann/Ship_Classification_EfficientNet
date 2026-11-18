"""Saliency = max over RGB channels of |d target logit / d RGB pixel|."""
from ..common import attribution_context
from ..input_gradients import InputGradientBase


class VanillaGradient(InputGradientBase):
    def generate(self, image, target_index=None):
        with attribution_context(self.model):
            rgb, logits, index = self.prepare(image, target_index)
            gradients = self.gradients(rgb, index)
            return self.result(gradients, logits, index, details={
                'aggregation': 'maximum absolute gradient across RGB channels',
                'gradient_space': 'resized, unnormalized RGB pixels',
            })
