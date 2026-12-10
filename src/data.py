"""GTSRB loading, ROI cropping, caching and track-aware splitting (M1)."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import datasets

NUM_CLASSES = 43
SPLIT_SEED = 42  # fixed, so every run and seed shares the same validation tracks

CLASS_NAMES = [
    "Speed 20", "Speed 30", "Speed 50", "Speed 60", "Speed 70", "Speed 80",
    "End speed 80", "Speed 100", "Speed 120", "No passing", "No passing >3.5t",
    "Right-of-way", "Priority road", "Yield", "Stop", "No vehicles",
    "No vehicles >3.5t", "No entry", "General caution", "Curve left",
    "Curve right", "Double curve", "Bumpy road", "Slippery road",
    "Road narrows right", "Road work", "Traffic signals", "Pedestrians",
    "Children", "Bicycles", "Ice/snow", "Wild animals", "End all limits",
    "Turn right", "Turn left", "Ahead only", "Straight or right",
    "Straight or left", "Keep right", "Keep left", "Roundabout",
    "End no passing", "End no passing >3.5t",
]


def track_id(path: str | Path) -> str:
    """Physical-sign track: class folder plus filename prefix."""
    path = Path(path)
    return f"{path.parent.name}/{path.stem.split('_', 1)[0]}"


def load_rois(root: str | Path, split: str) -> dict[str, tuple[int, int, int, int]]:
    """ROI boxes keyed by 'folder/filename' (train) or filename (test).

    Training filenames repeat across class folders, so the folder is part of the key.
    """
    base = Path(root) / "gtsrb"
    if split == "train":
        csv_files = sorted((base / "GTSRB" / "Training").glob("*/GT-*.csv"))
    else:
        csv_files = [base / "GT-final_test.csv"]
    rois = {}
    for csv_path in csv_files:
        with csv_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter=";", skipinitialspace=True):
                key = row["Filename"]
                if split == "train":
                    key = f"{csv_path.parent.name}/{key}"
                rois[key] = tuple(int(row[f"Roi.{c}"]) for c in ("X1", "Y1", "X2", "Y2"))
    if not rois:
        raise RuntimeError(f"No ROI annotations found for the {split} split under {base}")
    return rois


def load_split(root: str | Path, split: str, size: int = 64, download: bool = True) -> dict:
    """Crop to ROI, resize and cache a split as one uint8 tensor (N, 3, size, size)."""
    cache = Path(root) / f"cache_{split}_{size}.pt"
    if cache.exists():
        return torch.load(cache, weights_only=False)

    base = datasets.GTSRB(root=str(root), split=split, download=download)
    rois = load_rois(root, split)
    count = len(base._samples)
    images = torch.empty((count, 3, size, size), dtype=torch.uint8)
    labels = torch.empty(count, dtype=torch.long)
    roi_sizes = torch.empty((count, 2), dtype=torch.long)
    paths, tracks = [], []
    for index, (path, target) in enumerate(base._samples):
        path = Path(path)
        key = f"{path.parent.name}/{path.name}" if split == "train" else path.name
        x1, y1, x2, y2 = rois[key]  # a missing ROI is an error, not a silent skip
        with Image.open(path) as handle:
            # ROI end coordinates are inclusive; PIL's crop box is exclusive.
            image = handle.convert("RGB").crop((x1, y1, x2 + 1, y2 + 1))
        roi_sizes[index] = torch.tensor(image.size)
        image = image.resize((size, size), Image.BILINEAR)
        images[index] = torch.from_numpy(np.array(image)).permute(2, 0, 1)
        labels[index] = int(target)
        paths.append(str(path))
        tracks.append(track_id(path) if split == "train" else "")

    data = {"images": images, "labels": labels, "roi_sizes": roi_sizes,
            "paths": paths, "tracks": tracks}
    temporary = cache.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(cache)
    return data


def track_split(
    labels, tracks, val_fraction: float = 0.20, seed: int = SPLIT_SEED
) -> tuple[torch.Tensor, torch.Tensor]:
    """Class-stratified train/validation split that keeps each track on one side."""
    generator = torch.Generator().manual_seed(seed)
    groups: dict[int, dict[str, list[int]]] = {}
    for index, (label, track) in enumerate(zip(labels, tracks)):
        groups.setdefault(int(label), {}).setdefault(track, []).append(index)

    train_indices, val_indices = [], []
    for label in sorted(groups):
        names = sorted(groups[label])
        order = torch.randperm(len(names), generator=generator).tolist()
        val_count = max(1, round(len(names) * val_fraction))
        val_names = {names[i] for i in order[:val_count]}
        for name in names:
            (val_indices if name in val_names else train_indices).extend(groups[label][name])

    leaked = {tracks[i] for i in train_indices} & {tracks[i] for i in val_indices}
    if leaked:
        raise RuntimeError(f"Track leakage between train and validation: {sorted(leaked)[:5]}")
    return torch.tensor(train_indices), torch.tensor(val_indices)


def channel_stats(images: torch.Tensor, chunk: int = 2048) -> tuple[list[float], list[float]]:
    """Per-channel mean and std on the [0, 1] scale (training images only)."""
    total = torch.zeros(3, dtype=torch.float64)
    squared = torch.zeros(3, dtype=torch.float64)
    pixels = 0
    for start in range(0, len(images), chunk):
        batch = images[start:start + chunk].double() / 255.0
        total += batch.sum(dim=(0, 2, 3))
        squared += batch.pow(2).sum(dim=(0, 2, 3))
        pixels += batch.shape[0] * batch.shape[2] * batch.shape[3]
    mean = total / pixels
    std = (squared / pixels - mean.pow(2)).clamp_min(1e-12).sqrt()
    return mean.tolist(), std.tolist()
