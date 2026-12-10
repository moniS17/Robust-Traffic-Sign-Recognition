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
- **M3:** Training with saved configs, learning curves and validation accuracy for both models.
- **M4:** E1 (augmentation), E2 (regularization), E3 (scratch vs. transfer) and E4 (SGD vs. Adam) runner.
- **M5:** Validation-based selection, final test evaluation, tables, figures and failure-case analysis.

M3–M5 are implemented in code; the full runs and results are still to be produced.

## Commands

```bash
python -m src.train --model compact --augmentation geometric
python -m src.train --model compact --augmentation corruption
python -m src.train --model resnet18 --augmentation corruption
python -m src.evaluate --run outputs/runs/compact-corruption-sgd-seed42

python -m src.experiments                 # E1-E4 (add --quick for fewer runs)
python -m src.experiments --final-test    # test set, after selection is frozen
python -m src.report                      # results in outputs/report
```