"""
Model definitions for Parkinson's Disease Detection.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
from torchvision import models


class ConvBlock(nn.Module):
    """
    Convolutional block with Conv2d -> BatchNorm2d -> ReLU -> Dropout.
    """

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BaselineCNN(nn.Module):
    """
    Lightweight CNN tailored for small grayscale drawings.
    """

    def __init__(self, num_classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.feature_extractor = nn.Sequential(
            ConvBlock(3, 32, dropout),
            nn.MaxPool2d(2),
            ConvBlock(32, 64, dropout),
            nn.MaxPool2d(2),
            ConvBlock(64, 128, dropout),
            nn.MaxPool2d(2),
            ConvBlock(128, 256, dropout),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.feature_extractor(x)
        logits = self.classifier(x)
        return logits


def build_baseline_cnn(num_classes: int, dropout: float = 0.3) -> nn.Module:
    return BaselineCNN(num_classes=num_classes, dropout=dropout)


def build_transfer_model(
    num_classes: int,
    model_name: str = "resnet50",
    pretrained: bool = True,
    dropout: float = 0.3,
) -> Tuple[nn.Module, nn.Module]:
    """
    Build a transfer learning model and return the model along with the target layer for Grad-CAM.
    """

    if model_name.lower() == "resnet50":
        weights = None
        if pretrained:
            try:
                weights = models.ResNet50_Weights.IMAGENET1K_V2
            except AttributeError:
                weights = models.ResNet50_Weights.DEFAULT
        model = models.resnet50(weights=weights)
        num_ftrs = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Linear(num_ftrs, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )
        target_layer = model.layer4[-1]
    elif model_name.lower() == "mobilenetv2":
        weights = None
        if pretrained:
            try:
                weights = models.MobileNet_V2_Weights.IMAGENET1K_V2
            except AttributeError:
                weights = models.MobileNet_V2_Weights.DEFAULT
        model = models.mobilenet_v2(weights=weights)
        num_ftrs = model.classifier[-1].in_features
        model.classifier[-1] = nn.Sequential(
            nn.Linear(num_ftrs, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )
        target_layer = model.features[-1]
    else:
        raise ValueError(f"Unsupported transfer model: {model_name}")

    return model, target_layer


def count_trainable_parameters(model: nn.Module) -> int:
    """
    Count the number of trainable parameters in a model.
    """

    return sum(p.numel() for p in model.parameters() if p.requires_grad)

