import numpy as np
import torch

from src.augment import CONDITIONS, TEST_CORRUPTIONS, augment, corrupt
from src.data import load_split, track_split
from src.experiments import experiment_configs, final_test, run_sweep
from src.metrics import (classification_metrics, confusion, epochs_to_reach,
                         per_class_recall, robustness_summary)
from src.models import CompactCNN, build_model, count_parameters, set_train_mode
from src.report import build_report
from src.train import class_weights, config_name, make_config
from tests.fake_gtsrb import make_fake_gtsrb


def test_model_shapes_and_size():
    assert CompactCNN()(torch.randn(2, 3, 64, 64)).shape == (2, 43)
    assert 1.1e6 < count_parameters(CompactCNN()) < 1.3e6
    resnet = build_model(make_config(model="resnet18"), pretrained=False)
    assert resnet(torch.randn(2, 3, 64, 64)).shape == (2, 43)


def test_head_only_freezes_backbone():
    model = build_model(make_config(model="resnet18", head_only=True), pretrained=False)
    assert count_parameters(model, trainable_only=True) == 512 * 43 + 43
    set_train_mode(model, head_only=True)
    assert not model.bn1.training and model.fc.training


def test_augmentations_keep_shape_and_range():
    images = torch.rand(8, 3, 64, 64)
    for condition in CONDITIONS:
        out = augment(images, condition, torch.Generator().manual_seed(0))
        assert out.shape == images.shape and out.min() >= 0 and out.max() <= 1


def test_corruptions_are_deterministic_and_batch_independent():
    images = torch.rand(6, 3, 64, 64)
    for corruption in TEST_CORRUPTIONS:
        whole = corrupt(images, *corruption)
        split = torch.cat([corrupt(images[:4], *corruption),
                           corrupt(images[4:], *corruption, start_index=4)])
        torch.testing.assert_close(whole, split)
        assert whole.min() >= 0 and whole.max() <= 1


def test_metrics():
    targets, preds = np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1])
    assert classification_metrics(targets, preds)["accuracy"] == 0.75
    recall = per_class_recall(confusion(targets, preds))
    assert recall[0] == 0.5 and recall[1] == 1.0 and np.isnan(recall[2])
    summary = robustness_summary(0.9, {"a": 0.5, "b": 0.7})
    assert abs(summary["robustness_gap"] - 0.3) < 1e-9
    assert epochs_to_reach([0.5, 0.96]) == 2 and epochs_to_reach([0.5]) is None


def test_class_weights_favor_rare_classes():
    weights = class_weights(torch.tensor([0, 0, 0, 1]), num_classes=2)
    assert weights[1] > weights[0] and abs(weights.mean().item() - 1) < 1e-6


def test_run_names_are_unique():
    configs = [*experiment_configs("e1").values(), *experiment_configs("e2").values(),
               *experiment_configs("e3", "corruption").values()]
    unique_settings = {tuple(sorted(c.items())) for c in configs}
    assert len({config_name(c) for c in configs}) == len(unique_settings)


def test_roi_and_track_split(tmp_path):
    root = make_fake_gtsrb(tmp_path)
    data = load_split(root, "train", download=False)
    # Same filename in different class folders must keep its own ROI.
    for label in (0, 7):
        first = data["labels"].tolist().index(label)
        assert data["roi_sizes"][first].tolist() == [16 + label] * 2
    train_idx, val_idx = track_split(data["labels"], data["tracks"])
    assert not {data["tracks"][i] for i in train_idx} & {data["tracks"][i] for i in val_idx}
    assert len(train_idx) + len(val_idx) == len(data["labels"])
    assert set(data["labels"][val_idx].tolist()) == set(range(43))


def test_end_to_end_pipeline(tmp_path):
    root = str(make_fake_gtsrb(tmp_path / "data"))
    load_split(root, "train", 32, download=False)
    load_split(root, "test", 32, download=False)
    runs = str(tmp_path / "runs")
    run_sweep(["e1", "e2", "e3", "e4"], [1, 2], root, runs, image_size=32,
              overrides={"epochs": 1, "pretrained": False})
    final_test(root, runs)
    out = build_report(runs, tmp_path / "report", "test", root)
    for name in ("table1.csv", "table1.md", "hypotheses.md", "figure1_models.png",
                 "figure2_confusion.png", "worst_classes.csv", "failures_clean.png",
                 "learning_curves_e2.png"):
        assert (out / name).stat().st_size > 0
