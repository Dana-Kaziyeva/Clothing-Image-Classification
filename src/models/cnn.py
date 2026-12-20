"""Multi-label CNN models: a small scratch CNN and a fine-tuned ResNet-18."""

from __future__ import annotations

import torch
from torch import nn

from ..data.common import LABELS


class ScratchCNN(nn.Module):
    """Small four-block CNN trained from scratch for five-label classification."""

    def __init__(self, num_labels: int = len(LABELS), dropout: float = 0.1) -> None:
        super().__init__()
        self.features = nn.Sequential(
            self._block(3, 32),
            self._block(32, 64),
            self._block(64, 128),
            self._block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_labels),
        )

    @staticmethod
    def _block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(inputs)))


def build_model(
    name: str,
    *,
    num_labels: int = len(LABELS),
    dropout: float = 0.1,
    pretrained: bool = True,
) -> nn.Module:
    """Build ``scratch_cnn`` or ``resnet18`` with a five-logit head."""
    if name == "scratch_cnn":
        return ScratchCNN(num_labels=num_labels, dropout=dropout)
    if name == "resnet18":
        try:
            from torchvision import models
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError(
                "torchvision is required for resnet18; install it or use scratch_cnn"
            ) from exc
        weights = None
        if pretrained:
            weights = models.ResNet18_Weights.IMAGENET1K_V1
        model = models.resnet18(weights=weights)
        if dropout > 0:
            # Replace the final linear layer with dropout + linear head.
            model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(model.fc.in_features, num_labels))
        else:
            model.fc = nn.Linear(model.fc.in_features, num_labels)
        return model
    raise ValueError(f"Unknown model: {name}")


def count_parameters(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))
