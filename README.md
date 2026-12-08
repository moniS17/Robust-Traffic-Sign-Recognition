# Robust Traffic Sign Recognition

PyTorch implementation for evaluating compact-CNN robustness and transfer learning on GTSRB.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m src.train --model compact --augmentation none --epochs 1
```

The first run downloads GTSRB with torchvision and caches it under `data/gtsrb`.

## Milestones

- **M1:** GTSRB download, ROI crop, track-aware 80/20 validation split, fixed corruption settings.
- **M2:** Compact CNN and ResNet-18 pipelines, class-weighted loss, SGD/Adam, metrics, and unit-tested components.

## Commands

```bash
python -m src.train --model compact --augmentation geometric
python -m src.train --model compact --augmentation corruption
python -m src.train --model resnet18 --augmentation corruption --epochs 10
python -m src.evaluate --checkpoint checkpoints/compact-corruption-seed42.pt --data-type compact
```
