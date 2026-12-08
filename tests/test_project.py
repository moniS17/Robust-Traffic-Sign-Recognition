from pathlib import Path

import torch
from torchvision import transforms

from src.augment import augmentation, corrupt_tensor, normalize
from src.models import CompactCNN, create_resnet18


def test_compact_cnn_output_shape():
    model = CompactCNN()
    output = model(torch.randn(2, 3, 64, 64))
    assert output.shape == (2, 43)


def test_resnet18_output_shape():
    model = create_resnet18(pretrained=False)
    output = model(torch.randn(2, 3, 64, 64))
    assert output.shape == (2, 43)


def test_corruptions_preserve_shape_and_range():
    tensor = torch.rand(3, 64, 64)
    for kind, severity in (("blur", 2), ("noise", 0.1)):
        corrupted = corrupt_tensor(tensor, kind, severity)
        assert corrupted.shape == tensor.shape
        assert corrupted.min() >= 0
        assert corrupted.max() <= 1
