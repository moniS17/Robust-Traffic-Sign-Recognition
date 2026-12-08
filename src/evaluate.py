from __future__ import annotations

import argparse
import json

import torch
from torchvision import transforms

from src.augment import corrupt_tensor, normalize
from src.data import GTSRBWithRoi
from src.metrics import evaluate
from src.models import CompactCNN, create_resnet18


@torch.no_grad()
def corrupted_accuracy(model, dataset, device, kind, severity):
    model.eval()
    correct = 0
    pil_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])
    mean = torch.tensor((0.3337, 0.3064, 0.3171)).view(3, 1, 1)
    std = torch.tensor((0.2672, 0.2564, 0.2629)).view(3, 1, 1)
    for index in range(len(dataset)):
        image, target = dataset[index]
        if isinstance(image, torch.Tensor):
            tensor = image
        else:
            tensor = pil_transform(image)
        tensor = corrupt_tensor(tensor, kind, severity)
        tensor = (tensor - mean) / std
        logits = model(tensor.unsqueeze(0).to(device))
        correct += logits.argmax(dim=1).item() == target
    return correct / len(dataset)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--data-type", choices=["compact", "resnet18"], default="compact")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = CompactCNN() if args.data_type == "compact" else create_resnet18(pretrained=False)
    model.load_state_dict(checkpoint["model"])
    model = model.to(device)

    test_clean = GTSRBWithRoi(args.data_root, "test", transform=normalize())
    clean = evaluate(model, torch.utils.data.DataLoader(test_clean, batch_size=128, shuffle=False), device)

    raw_test = GTSRBWithRoi(args.data_root, "test", transform=None)
    results = {"clean": clean, "corruptions": {}}
    for kind, severities in {"blur": (1, 2, 3), "noise": (0.05, 0.10, 0.20)}.items():
        for severity in severities:
            key = f"{kind}_{severity}"
            results["corruptions"][key] = corrupted_accuracy(model, raw_test, device, kind, severity)

    mca = sum(results["corruptions"].values()) / len(results["corruptions"])
    results["mean_corrupted_accuracy"] = mca
    results["robustness_gap"] = clean["accuracy"] - mca
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
