from __future__ import annotations

import torch
from torch import nn
from torchvision import models


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, use_bn: bool = True) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)]
        if use_bn:
            layers.append(nn.BatchNorm2d(out_channels))
        layers += [nn.ReLU(inplace=True), nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)]
        if use_bn:
            layers.append(nn.BatchNorm2d(out_channels))
        layers += [nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CompactCNN(nn.Module):
    def __init__(
        self,
        num_classes: int = 43,
        use_bn: bool = True,
        use_dropout: bool = True,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32, use_bn),
            ConvBlock(32, 64, use_bn),
            ConvBlock(64, 128, use_bn),
            ConvBlock(128, 256, use_bn),
            nn.AdaptiveAvgPool2d(1),
        )
        self.dropout = nn.Dropout(p=0.35) if use_dropout else nn.Identity()
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(self.dropout(x))


def create_resnet18(num_classes: int = 43, pretrained: bool = True) -> nn.Module:
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def freeze_backbone(model: nn.Module) -> None:
    """Head-only fine-tuning: only the final linear layer of ResNet-18 learns."""
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith("fc.")


def set_train_mode(model: nn.Module, head_only: bool) -> None:
    if head_only:
        model.eval()  # keep frozen batch-norm running statistics unchanged
        model.fc.train()
    else:
        model.train()


def build_model(config: dict, pretrained: bool | None = None) -> nn.Module:
    """Build the model described by a run config (used by training and evaluation)."""
    if config["model"] == "compact":
        return CompactCNN(use_bn=config["use_bn"], use_dropout=config["use_dropout"])
    if pretrained is None:
        pretrained = config["pretrained"]
    model = create_resnet18(pretrained=pretrained)
    if config["head_only"]:
        freeze_backbone(model)
    return model


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
