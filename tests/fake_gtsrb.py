"""Tiny synthetic dataset in GTSRB's on-disk layout, for tests only."""
from pathlib import Path

import numpy as np
from PIL import Image

HEADER = "Filename;Width;Height;Roi.X1;Roi.Y1;Roi.X2;Roi.Y2;ClassId\n"


def make_fake_gtsrb(root, classes=43, tracks=3, frames=2, test_per_class=2) -> Path:
    root = Path(root)
    rng = np.random.default_rng(0)
    train = root / "gtsrb" / "GTSRB" / "Training"
    test = root / "gtsrb" / "GTSRB" / "Final_Test" / "Images"
    test.mkdir(parents=True)

    def save(path):
        Image.fromarray(rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)).save(path)

    for label in range(classes):
        folder = train / f"{label:05d}"
        folder.mkdir(parents=True)
        rows = [HEADER]
        # ROI differs per class although filenames repeat across folders.
        end = 20 + label % 10
        for track in range(tracks):
            for frame in range(frames):
                name = f"{track:05d}_{frame:05d}.ppm"
                save(folder / name)
                rows.append(f"{name};40;40;5;5;{end};{end};{label}\n")
        (folder / f"GT-{label:05d}.csv").write_text("".join(rows))

    rows = [HEADER]
    for index in range(classes * test_per_class):
        name = f"{index:05d}.ppm"
        save(test / name)
        rows.append(f"{name};40;40;5;5;34;34;{index % classes}\n")
    (root / "gtsrb" / "GT-final_test.csv").write_text("".join(rows))
    return root
