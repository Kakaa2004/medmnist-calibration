"""Model architectures: a small CNN baseline and a ResNet-18 variant."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import resnet18

from medcalib.config import ModelConfig


class SmallCNN(nn.Module):
    """Three-block convolutional classifier sized for 28-64px inputs."""

    def __init__(self, in_channels: int, num_classes: int, width: int = 32):
        """Build the feature extractor and linear head.

        Args:
            in_channels: Number of input channels (1 or 3).
            num_classes: Number of output classes.
            width: Base channel width of the first block.
        """

        super().__init__()

        def conv_block(in_feat: int, out_feat: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_feat, out_feat, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_feat),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            conv_block(in_channels, width),
            conv_block(width, width * 2),
            conv_block(width * 2, width * 4),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(width * 4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return logits of shape ``(batch, num_classes)``."""
        return self.classifier(self.features(x))


def build_model(cfg: ModelConfig, in_channels: int, num_classes: int) -> nn.Module:
    """Instantiate the configured backbone.

    Args:
        cfg: Model configuration.
        in_channels: Input channels of the dataset (1 or 3).
        num_classes: Number of classes.

    Returns:
        An ``nn.Module`` mapping images to class logits.

    Raises:
        ValueError: If the architecture name is unknown.
    """
    if cfg.arch == "smallcnn":
        return SmallCNN(in_channels, num_classes)
    if cfg.arch == "resnet18":
        pretrained = cfg.pretrained
        weights = None
        if pretrained:
            from torchvision.models import ResNet18_Weights

            weights = ResNet18_Weights.IMAGENET1K_V1
        model = resnet18(weights=weights, num_classes=num_classes)
        old_conv1_weight = model.conv1.weight.data.clone()
        model.conv1 = nn.Conv2d(
            in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        model.maxpool = nn.Identity()
        if weights is not None and in_channels != 3:
            # Reuse ImageNet RGB filters by averaging over the input channels.
            averaged = old_conv1_weight.mean(dim=1, keepdim=True)
            model.conv1.weight.data = averaged.repeat(1, in_channels, 1, 1)
        return model
    raise ValueError(
        f"Unknown architecture '{cfg.arch}'. Expected 'smallcnn' or 'resnet18'."
    )


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
