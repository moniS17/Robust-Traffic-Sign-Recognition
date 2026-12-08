from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Iterable

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets
from torchvision.transforms import InterpolationMode


class GTSRBWithRoi(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str,
        transform: Callable | None = None,
        crop_to_roi: bool = True,
    ) -> None:
        self.base = datasets.GTSRB(root=str(root), split=split, download=True)
        self.transform = transform
        self.crop_to_roi = crop_to_roi
        self.root = Path(root)
        self.rois = self._load_rois(split)

    def _load_rois(self, split: str) -> dict[str, tuple[int, int, int, int]]:
        rois: dict[str, tuple[int, int, int, int]] = {}
        gtsrb_root = self.root / "gtsrb" / "GTSRB"
        if split == "train":
            for csv_path in (gtsrb_root / "Training").glob("*/GT-*.csv"):
                with csv_path.open(newline="", encoding="utf-8") as handle:
                    for row in csv.DictReader(handle, delimiter=";"):
                        rois[row["Filename"]] = (
                            int(row["Roi.X1"]),
                            int(row["Roi.Y1"]),
                            int(row["Roi.X2"]),
                            int(row["Roi.Y2"]),
                        )
        else:
            csv_path = gtsrb_root / "Final_Test" / "Images" / "GT-final_test.test.csv"
            with csv_path.open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle, delimiter=";"):
                    rois[row["Filename"]] = (
                        int(row["Roi.X1"]),
                        int(row["Roi.Y1"]),
                        int(row["Roi.X2"]),
                        int(row["Roi.Y2"]),
                    )
        return rois

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        path, target = self.base._samples[index]
        image = Image.open(path).convert("RGB")
        filename = Path(path).name
        if self.crop_to_roi:
            roi = self.rois.get(filename)
            if roi is not None:
                image = image.crop(roi)
        if self.transform is not None:
            image = self.transform(image)
        return image, target


def track_id(path: str) -> str:
    """Derive GTSRB physical-track ID from its filename."""
    parent = Path(path).parent.name
    filename = Path(path).stem
    track = filename.split("_", 1)[0]
    return f"{parent}/{track}"


def track_split(
    dataset: GTSRBWithRoi,
    val_fraction: float = 0.20,
    seed: int = 42,
) -> tuple[Subset, Subset]:
    """Split training tracks into stratified 80/20 train and validation subsets."""
    rng = torch.Generator().manual_seed(seed)
    groups: dict[int, dict[str, list[int]]] = {}

    for index, (path, target) in enumerate(dataset.base._samples):
        target = int(target)
        groups.setdefault(target, {}).setdefault(track_id(path), []).append(index)

    train_indices: list[int] = []
    val_indices: list[int] = []
    for class_tracks in groups.values():
        track_ids = list(class_tracks)
        perm = torch.randperm(len(track_ids), generator=rng).tolist()
        val_count = max(1, round(len(track_ids) * val_fraction))
        val_track_set = {track_ids[i] for i in perm[:val_count]}
        for track_id_value, indices in class_tracks.items():
            (val_indices if track_id_value in val_track_set else train_indices).extend(indices)

    return Subset(dataset, train_indices), Subset(dataset, val_indices)


def make_loaders(
    root: str,
    train_transform: Callable,
    eval_transform: Callable,
    batch_size: int = 128,
    seed: int = 42,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_full = GTSRBWithRoi(root, "train", transform=train_transform)
    train_set, val_set = track_split(train_full, seed=seed)

    train_subset = torch.utils.data.Subset(
        GTSRBWithRoi(root, "train", transform=train_transform),
        train_set.indices,
    )
    val_subset = torch.utils.data.Subset(
        GTSRBWithRoi(root, "train", transform=eval_transform),
        val_set.indices,
    )
    test_set = GTSRBWithRoi(root, "test", transform=eval_transform)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader
