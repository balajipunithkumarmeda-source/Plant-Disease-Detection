"""
Model definitions for PlantVillage 38-class disease classification.

    build_model("custom_cnn")        -> CustomCNN trained from scratch
    build_model("efficientnet_b0")   -> ImageNet-pretrained EfficientNet-B0
                                        with a new 38-class head

Both expect ImageNet-normalized [N, 3, 224, 224] tensors, which is exactly
what transforms.py produces.
"""

import torch
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

MODEL_NAMES = ("custom_cnn", "efficientnet_b0")


# --------------------------------------------------
# 1. CUSTOM CNN BASELINE
# --------------------------------------------------

def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Two 3x3 conv-BN-ReLU layers followed by 2x2 max pooling."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CustomCNN(nn.Module):
    """Compact VGG-style CNN trained from scratch.

    224 -> 112 -> 56 -> 28 -> 14 -> 7 spatially, then global average
    pooling, dropout and a linear classifier (~2.4M parameters).
    """

    def __init__(self, num_classes: int = 38, channels=(32, 64, 128, 256, 256),
                 dropout: float = 0.3):
        super().__init__()
        blocks, in_channels = [], 3
        for out_channels in channels:
            blocks.append(conv_block(in_channels, out_channels))
            in_channels = out_channels
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(in_channels, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


# --------------------------------------------------
# 2. EFFICIENTNET-B0 TRANSFER LEARNING
# --------------------------------------------------

def build_efficientnet_b0(num_classes: int = 38, pretrained: bool = True) -> nn.Module:
    """EfficientNet-B0 with its 1000-class head replaced by a 38-class head.

    Set pretrained=False when rebuilding a model only to load a saved
    checkpoint (avoids an unnecessary weight download).
    """
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features          # 1280
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze the feature extractor (`model.features`).
    The classifier always stays trainable."""
    for parameter in model.features.parameters():
        parameter.requires_grad = trainable
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True


def backbone_is_frozen(model: nn.Module) -> bool:
    return hasattr(model, "features") and not any(
        p.requires_grad for p in model.features.parameters()
    )


# --------------------------------------------------
# 3. FACTORY AND UTILITIES
# --------------------------------------------------

def build_model(name: str, num_classes: int = 38, pretrained: bool = True) -> nn.Module:
    if name == "custom_cnn":
        return CustomCNN(num_classes=num_classes)
    if name == "efficientnet_b0":
        return build_efficientnet_b0(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}")


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """(total parameters, trainable parameters)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
