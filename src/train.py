from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch import nn

from src.augment import augmentation, normalize
from src.data import make_loaders
from src.metrics import evaluate
from src.models import CompactCNN, create_resnet18


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.enable_grad
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
    return total_loss / len(loader.dataset)


def class_weights(train_loader, num_classes: int = 43, device="cpu") -> torch.Tensor:
    counts = torch.zeros(num_classes, dtype=torch.long)
    for _, labels in train_loader:
        counts += torch.bincount(labels, minlength=num_classes).cpu()
    weights = 1.0 / counts.clamp_min(1).float()
    weights = weights * num_classes / weights.sum()
    return weights.to(device)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["compact", "resnet18"], default="compact")
    parser.add_argument("--augmentation", choices=["none", "geometric", "corruption"], default="corruption")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--optimizer", choices=["sgd", "adam"], default="sgd")
    parser.add_argument("--use-bn", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-dropout", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output", default="checkpoints")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader = make_loaders(
        args.data_root,
        augmentation(args.augmentation),
        normalize(),
        batch_size=args.batch_size,
        seed=args.seed,
    )

    if args.model == "compact":
        model = CompactCNN(use_bn=args.use_bn, use_dropout=args.use_dropout)
    else:
        model = create_resnet18(pretrained=True)
    model = model.to(device)

    weights = class_weights(train_loader, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    if args.optimizer == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    run_name = f"{args.model}-{args.augmentation}-seed{args.seed}"
    history = {"train_loss": [], "val_accuracy": [], "val_macro_f1": []}
    best_val_loss = float("inf")
    stale_epochs = 0

    for epoch in range(args.epochs):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, val_loader, device)
        val_loss = 0.0
        val_count = 0
        model.eval()
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                batch_loss = criterion(model(images), labels)
                val_loss += batch_loss.item() * labels.size(0)
                val_count += labels.size(0)
        val_loss /= max(1, val_count)
        history["train_loss"].append(train_loss)
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["val_macro_f1"].append(val_metrics["macro_f1"])
        print(f"epoch={epoch + 1} train_loss={train_loss:.4f} val_acc={val_metrics['accuracy']:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            stale_epochs = 0
            torch.save({"model": model.state_dict(), "args": vars(args), "history": history}, output / f"{run_name}.pt")
        else:
            stale_epochs += 1
        if stale_epochs >= 5:
            break
        scheduler.step()

    with (output / f"{run_name}-history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)


if __name__ == "__main__":
    main()
