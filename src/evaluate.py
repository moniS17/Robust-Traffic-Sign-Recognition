"""Evaluate one trained run on clean and corrupted validation or test images."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.augment import TEST_CORRUPTIONS, corruption_key
from src.data import SPLIT_SEED, load_split, track_split
from src.metrics import classification_metrics, predict, robustness_summary
from src.models import build_model


def load_eval_data(data_root: str, split: str, size: int) -> dict:
    if split == "test":
        return load_split(data_root, "test", size)
    data = load_split(data_root, "train", size)
    _, val_idx = track_split(data["labels"], data["tracks"], seed=SPLIT_SEED)
    return {"images": data["images"][val_idx], "labels": data["labels"][val_idx]}


def evaluate_run(run_dir: str | Path, split: str = "val", data_root: str = "data",
                 data: dict | None = None) -> dict:
    """Write eval_<split>.json and preds_<split>.npz; reuse them if already present."""
    run_dir = Path(run_dir)
    result_path = run_dir / f"eval_{split}.json"
    if result_path.exists():
        return json.loads(result_path.read_text())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = build_model(config, pretrained=False)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    if data is None:
        data = load_eval_data(data_root, split, config["image_size"])
    targets = data["labels"].numpy()

    saved = {"targets": targets}
    results = {"corruptions": {}}
    for corruption in (None, *TEST_CORRUPTIONS):
        key = "clean" if corruption is None else corruption_key(*corruption)
        logits = predict(model, data["images"], checkpoint["mean"], checkpoint["std"],
                         device, corruption)
        probabilities = logits.softmax(1)
        confidence, predictions = probabilities.max(1)
        saved[f"pred_{key}"] = predictions.numpy()
        saved[f"conf_{key}"] = confidence.numpy()
        scores = classification_metrics(targets, predictions.numpy())
        if corruption is None:
            results["clean"] = scores
        else:
            results["corruptions"][key] = scores["accuracy"]
    results.update(robustness_summary(results["clean"]["accuracy"], results["corruptions"]))

    np.savez_compressed(run_dir / f"preds_{split}.npz", **saved)
    result_path.write_text(json.dumps(results, indent=2))
    return results


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="e.g. outputs/runs/<run-name>")
    parser.add_argument("--split", choices=["val", "test"], default="val",
                        help="use test only after model selection is frozen")
    parser.add_argument("--data-root", default="data")
    args = parser.parse_args(argv)
    print(json.dumps(evaluate_run(args.run, args.split, args.data_root), indent=2))


if __name__ == "__main__":
    main()
