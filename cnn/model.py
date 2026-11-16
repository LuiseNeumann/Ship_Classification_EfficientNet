import torch.nn as nn
from torchvision.models import efficientnet_b2, EfficientNet_B2_Weights


def create_model(num_classes=5, dropout=0.5, pretrained=True, freeze_backbone=False):
    """EfficientNet-B2 + 3 FC layers (256 -> 256 -> 5).

    The paper mentions 3 FC layers and Table 4 lists a 256 feature vector,
    but does not specify every detail of their connections; this is an
    explicitly documented reproducible interpretation, not original code.
    """
    weights = EfficientNet_B2_Weights.IMAGENET1K_V1 if pretrained else None
    net = efficientnet_b2(weights=weights)
    if freeze_backbone:
        for p in net.features.parameters():
            p.requires_grad = False
    in_features = net.classifier[1].in_features  # 1408 for B2
    net.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=dropout),
        nn.Linear(256, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=dropout),
        nn.Linear(256, num_classes),
    )
    return net
