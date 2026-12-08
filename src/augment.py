from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from torchvision import transforms


MEAN = (0.3337, 0.3064, 0.3171)
STD = (0.2672, 0.2564, 0.2629)


def normalize(size: int = 64):
    return transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def augmentation(condition: str = "corruption"):
    geometric = [
        transforms.RandomRotation(degrees=8),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
    ]
    if condition == "none":
        train_ops: list = []
    elif condition == "geometric":
        train_ops = geometric
    else:
        train_ops = geometric + [CorruptionAware()]
    train_ops += [transforms.Resize((64, 64), interpolation=transforms.InterpolationMode.BILINEAR)]
    train_ops += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(train_ops)


class CorruptionAware:
    def __call__(self, image):
        if random.random() < 0.5:
            sigma = random.uniform(0.5, 2.5)
            image = transforms.GaussianBlur(kernel_size=9, sigma=(sigma, sigma))(image)
        if random.random() < 0.5:
            sigma = random.uniform(0.02, 0.15)
            tensor = transforms.ToTensor()(image)
            tensor = torch.clamp(tensor + torch.randn_like(tensor) * sigma, 0, 1)
            image = transforms.ToPILImage()(tensor)
        return image


def corrupt_tensor(tensor: torch.Tensor, kind: str, severity: float) -> torch.Tensor:
    tensor = tensor.detach().cpu()
    if kind == "blur":
        pil = transforms.ToPILImage()(tensor.clamp(0, 1))
        pil = transforms.GaussianBlur(kernel_size=9, sigma=(severity, severity))(pil)
        return transforms.ToTensor()(pil)
    if kind == "noise":
        return torch.clamp(tensor + torch.randn_like(tensor) * severity, 0, 1)
    raise ValueError(f"Unknown corruption kind: {kind}")
