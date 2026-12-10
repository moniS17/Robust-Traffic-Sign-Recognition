"""Train one configuration: class-weighted loss, SGD/Adam, cosine decay, early stopping."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.augment import CONDITIONS, augment, normalize
from src.data import NUM_CLASSES, SPLIT_SEED, channel_stats, load_split, track_split
from src.metrics import classification_metrics, epochs_to_reach, predict
from src.models import build_model, count_parameters, set_train_mode

DEFAULTS = {
    "model": "compact", "augmentation": "corruption", "optimizer": "sgd",
    "use_bn": True, "use_dropout": True, "weight_decay": 5e-4, "head_only": False,
    "pretrained": True, "seed": 42, "epochs": None, "lr": None, "batch_size": 128,
    "patience": 5, "image_size": 64,
}


def make_config(**overrides) -> dict:
    unknown = set(overrides) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown config keys: {unknown}")
    config = {**DEFAULTS, **overrides}
    if config["head_only"] and config["model"] != "resnet18":
        raise ValueError("head_only applies to resnet18 only")
    if config["epochs"] is None:
        config["epochs"] = 30 if config["model"] == "compact" else 10
    if config["lr"] is None:
        config["lr"] = 1e-2 if config["optimizer"] == "sgd" else 1e-3
    return config


def config_name(config: dict) -> str:
    """Unique name for a configuration (without seed), so ablations never overwrite."""
    parts = [config["model"]]
    if config["head_only"]:
        parts.append("headonly")
    parts += [config["augmentation"], config["optimizer"]]
    if config["model"] == "compact":
        if not config["use_bn"]:
            parts.append("nobn")
        if not config["use_dropout"]:
            parts.append("nodrop")
    elif not config["pretrained"]:
        parts.append("scratch")
    if config["weight_decay"] == 0:
        parts.append("nowd")
    elif config["weight_decay"] != DEFAULTS["weight_decay"]:
        parts.append(f"wd{config['weight_decay']:g}")
    if config["image_size"] != 64:
        parts.append(f"px{config['image_size']}")
    return "-".join(parts)


def run_name(config: dict) -> str:
    return f"{config_name(config)}-seed{config['seed']}"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def class_weights(labels: torch.Tensor, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """Inverse-frequency weights with mean 1."""
    counts = torch.bincount(labels, minlength=num_classes)
    weights = 1.0 / counts.clamp_min(1).float()
    return weights * num_classes / weights.sum()


def train_run(config: dict, data_root: str = "data", output: str = "outputs/runs",
              overwrite: bool = False, data: dict | None = None) -> Path:
    """Train one run. A finished run is skipped, so interrupted sweeps can resume."""
    run_dir = Path(output) / run_name(config)
    summary_path = run_dir / "summary.json"
    if summary_path.exists() and not overwrite:
        saved = json.loads((run_dir / "config.json").read_text())
        if saved != config:
            raise RuntimeError(f"{run_dir} was trained with different settings; "
                               "use --overwrite or another --output")
        print(f"skip (already trained): {run_dir.name}")
        return run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    for stale in [summary_path, *run_dir.glob("eval_*.json"), *run_dir.glob("preds_*.npz")]:
        stale.unlink(missing_ok=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    seed_everything(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if data is None:
        data = load_split(data_root, "train", config["image_size"])
    train_idx, val_idx = track_split(data["labels"], data["tracks"], seed=SPLIT_SEED)
    train_images, train_labels = data["images"][train_idx], data["labels"][train_idx]
    val_images, val_labels = data["images"][val_idx], data["labels"][val_idx]
    mean, std = channel_stats(train_images)

    model = build_model(config).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_labels).to(device))
    parameters = [p for p in model.parameters() if p.requires_grad]
    if config["optimizer"] == "sgd":
        optimizer = torch.optim.SGD(parameters, lr=config["lr"], momentum=0.9,
                                    weight_decay=config["weight_decay"])
    else:
        optimizer = torch.optim.Adam(parameters, lr=config["lr"],
                                     weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])

    shuffle_rng = torch.Generator().manual_seed(config["seed"])
    augment_rng = torch.Generator().manual_seed(config["seed"] + 1)
    keys = ("train_loss", "train_accuracy", "val_loss", "val_accuracy", "val_macro_f1", "lr")
    history = {key: [] for key in keys}
    best_loss, best_epoch, stale_epochs = float("inf"), 0, 0
    started = time.perf_counter()

    for epoch in range(1, config["epochs"] + 1):
        set_train_mode(model, config["head_only"])
        loss_sum, weight_sum, correct, seen = 0.0, 0.0, 0, 0
        order = torch.randperm(len(train_labels), generator=shuffle_rng)
        for batch_idx in order.split(config["batch_size"]):
            if len(batch_idx) < 2:
                continue  # batch norm needs at least two samples
            images = train_images[batch_idx].to(device).float() / 255.0
            labels = train_labels[batch_idx].to(device)
            images = normalize(augment(images, config["augmentation"], augment_rng), mean, std)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            weight = criterion.weight[labels].sum().item()
            loss_sum += loss.item() * weight
            weight_sum += weight
            correct += (logits.argmax(1) == labels).sum().item()
            seen += len(labels)

        logits = predict(model, val_images, mean, std, device)
        val_loss = nn.functional.cross_entropy(logits, val_labels,
                                               weight=criterion.weight.cpu()).item()
        scores = classification_metrics(val_labels.numpy(), logits.argmax(1).numpy())
        history["train_loss"].append(loss_sum / weight_sum)
        history["train_accuracy"].append(correct / seen)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(scores["accuracy"])
        history["val_macro_f1"].append(scores["macro_f1"])
        history["lr"].append(optimizer.param_groups[0]["lr"])
        (run_dir / "history.json").write_text(json.dumps(history, indent=2))
        print(f"{run_dir.name} epoch={epoch} train_loss={history['train_loss'][-1]:.4f} "
              f"val_loss={val_loss:.4f} val_acc={scores['accuracy']:.4f}", flush=True)
        scheduler.step()

        if val_loss < best_loss:
            best_loss, best_epoch, stale_epochs = val_loss, epoch, 0
            torch.save({"model": model.state_dict(), "config": config,
                        "mean": mean, "std": std}, run_dir / "best.pt")
        else:
            stale_epochs += 1
            if stale_epochs >= config["patience"]:
                break

    if best_epoch == 0:
        raise RuntimeError(f"{run_dir.name}: validation loss was never finite (training diverged)")
    summary = {
        "best_epoch": best_epoch,
        "epochs_run": len(history["val_loss"]),
        "epochs_to_95": epochs_to_reach(history["val_accuracy"]),
        "training_seconds": time.perf_counter() - started,
        "parameters": count_parameters(model),
        "trainable_parameters": count_parameters(model, trainable_only=True),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    return run_dir


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    flag = argparse.BooleanOptionalAction
    parser.add_argument("--model", choices=["compact", "resnet18"], default="compact")
    parser.add_argument("--augmentation", choices=CONDITIONS, default="corruption")
    parser.add_argument("--optimizer", choices=["sgd", "adam"], default="sgd")
    parser.add_argument("--use-bn", action=flag, default=True)
    parser.add_argument("--use-dropout", action=flag, default=True)
    parser.add_argument("--pretrained", action=flag, default=True)
    parser.add_argument("--head-only", action="store_true")
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--epochs", type=int, help="default: 30 compact, 10 resnet18")
    parser.add_argument("--lr", type=float, help="default: 0.01 SGD, 0.001 Adam")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output", default="outputs/runs")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = vars(parse_args(argv))
    run_args = {key: args.pop(key) for key in ("data_root", "output", "overwrite")}
    train_run(make_config(**args), **run_args)


if __name__ == "__main__":
    main()
