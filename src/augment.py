"""Batched augmentation and corruptions. All inputs are (B, 3, H, W) floats in [0, 1].

Random numbers come from CPU generators, so a seed gives the same draws on CPU and GPU.
"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

CONDITIONS = ("none", "geometric", "corruption")
TEST_CORRUPTIONS = (
    ("blur", 1.0), ("blur", 2.0), ("blur", 3.0),
    ("noise", 0.05), ("noise", 0.10), ("noise", 0.20),
)
CORRUPTION_SEED = 2024


def corruption_key(kind: str, severity: float) -> str:
    return f"{kind}_{severity:g}"


def _uniform(count: int, low: float, high: float, generator: torch.Generator) -> torch.Tensor:
    return torch.rand(count, generator=generator) * (high - low) + low


def gaussian_blur(images: torch.Tensor, sigmas: torch.Tensor) -> torch.Tensor:
    """Separable Gaussian blur with one sigma per image; kernel covers 3 sigma."""
    batch, channels, height, width = images.shape
    sigmas = sigmas.to(images.device, images.dtype).clamp_min(1e-3)
    radius = max(1, math.ceil(3 * float(sigmas.max())))
    offsets = torch.arange(-radius, radius + 1, device=images.device, dtype=images.dtype)
    kernels = torch.exp(-0.5 * (offsets[None] / sigmas[:, None]) ** 2)
    kernels = (kernels / kernels.sum(dim=1, keepdim=True)).repeat_interleave(channels, dim=0)
    groups = batch * channels
    out = images.reshape(1, groups, height, width)
    out = F.conv2d(F.pad(out, (radius, radius, 0, 0), mode="reflect"),
                   kernels[:, None, None, :], groups=groups)
    out = F.conv2d(F.pad(out, (0, 0, radius, radius), mode="reflect"),
                   kernels[:, None, :, None], groups=groups)
    return out.reshape(batch, channels, height, width)


def geometric_color(images: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Rotation +/-8 deg, scale 0.9-1.1, translation +/-10%, brightness/contrast +/-20%.

    No horizontal flips: left/right signs would change class.
    """
    count, device = len(images), images.device
    angle = _uniform(count, -8, 8, generator) * math.pi / 180
    scale = _uniform(count, 0.9, 1.1, generator)
    theta = torch.zeros(count, 2, 3)
    theta[:, 0, 0] = theta[:, 1, 1] = torch.cos(angle) / scale
    theta[:, 0, 1] = -torch.sin(angle) / scale
    theta[:, 1, 0] = torch.sin(angle) / scale
    theta[:, 0, 2] = _uniform(count, -0.2, 0.2, generator)  # grid spans 2 units
    theta[:, 1, 2] = _uniform(count, -0.2, 0.2, generator)
    grid = F.affine_grid(theta.to(device), list(images.shape), align_corners=False)
    images = F.grid_sample(images, grid, padding_mode="border", align_corners=False)

    brightness = _uniform(count, 0.8, 1.2, generator).view(-1, 1, 1, 1).to(device)
    contrast = _uniform(count, 0.8, 1.2, generator).view(-1, 1, 1, 1).to(device)
    images = (images * brightness).clamp(0, 1)
    gray = images.mean(dim=(1, 2, 3), keepdim=True)
    return ((images - gray) * contrast + gray).clamp(0, 1)


def corruption_aware(images: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Blur sigma~U[0.5, 2.5] and noise sigma~U[0.02, 0.15], each with probability 0.5."""
    count = len(images)
    blur_mask = torch.rand(count, generator=generator) < 0.5
    blur_sigma = _uniform(count, 0.5, 2.5, generator)
    noise_mask = torch.rand(count, generator=generator) < 0.5
    noise_sigma = _uniform(count, 0.02, 0.15, generator)

    images = images.clone()
    if blur_mask.any():
        mask = blur_mask.to(images.device)
        images[mask] = gaussian_blur(images[mask], blur_sigma[blur_mask])
    noise = torch.randn(images.shape, generator=generator).to(images.device)
    strength = (noise_sigma * noise_mask).view(-1, 1, 1, 1).to(images.device)
    return (images + noise * strength).clamp(0, 1)


def augment(images: torch.Tensor, condition: str, generator: torch.Generator) -> torch.Tensor:
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown augmentation condition: {condition}")
    if condition == "none":
        return images
    images = geometric_color(images, generator)
    if condition == "corruption":
        images = corruption_aware(images, generator)
    return images


def corrupt(
    images: torch.Tensor, kind: str, severity: float,
    start_index: int = 0, seed: int = CORRUPTION_SEED,
) -> torch.Tensor:
    """Deterministic test corruption.

    Noise is seeded by each image's position in the split, so the corrupted set does
    not depend on the model, training seed or batch size. start_index is the position
    of images[0].
    """
    if kind == "blur":
        return gaussian_blur(images, torch.full((len(images),), float(severity))).clamp(0, 1)
    if kind == "noise":
        level = int(round(severity * 1000))
        generator = torch.Generator()
        noise = torch.empty(images.shape)
        for offset in range(len(images)):
            generator.manual_seed(seed * 100_000_000 + level * 100_000 + start_index + offset)
            noise[offset] = torch.randn(images.shape[1:], generator=generator)
        return (images + noise.to(images.device) * severity).clamp(0, 1)
    raise ValueError(f"Unknown corruption kind: {kind}")


def normalize(images: torch.Tensor, mean, std) -> torch.Tensor:
    mean = torch.as_tensor(mean, device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
    std = torch.as_tensor(std, device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
    return (images - mean) / std
