"""E1-E4 definitions, resumable sweep, validation-only selection and the final test pass."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.augment import CONDITIONS
from src.evaluate import evaluate_run, load_eval_data
from src.train import config_name, make_config, run_name, train_run

SEEDS = (42, 43, 44)
EXPERIMENTS = ("e1", "e2", "e3", "e4")


def experiment_configs(experiment: str, best_aug: str | None = None,
                       best_config: dict | None = None, quick: bool = False,
                       image_size: int = 64) -> dict[str, dict]:
    """Labelled configurations (seed not set) for one experiment."""
    def cfg(**kwargs):
        return make_config(image_size=image_size, **kwargs)

    if experiment == "e1":
        return {condition: cfg(augmentation=condition) for condition in CONDITIONS}
    if experiment == "e2":
        return {"full": cfg(), "no_bn": cfg(use_bn=False),
                "no_dropout": cfg(use_dropout=False), "no_weight_decay": cfg(weight_decay=0.0)}
    if experiment == "e3":
        configs = {"compact": cfg(augmentation=best_aug),
                   "resnet18_full": cfg(model="resnet18", augmentation=best_aug)}
        if not quick:
            configs["resnet18_head"] = cfg(model="resnet18", augmentation=best_aug,
                                           head_only=True)
        return configs
    if experiment == "e4":
        adam = {**best_config, "optimizer": "adam", "lr": 1e-3}
        return {"sgd": best_config, "adam": adam}
    raise ValueError(experiment)


def best_on_validation(configs: dict[str, dict], seeds, output: str) -> str:
    """Label with the highest mean validation mCA (ties broken by clean accuracy)."""
    scores = {}
    for label, config in configs.items():
        results = []
        for seed in seeds:
            path = Path(output) / run_name({**config, "seed": seed}) / "eval_val.json"
            if not path.exists():
                raise RuntimeError(f"Missing {path}; run the earlier experiment first")
            results.append(json.loads(path.read_text()))
        scores[label] = (np.mean([r["mean_corrupted_accuracy"] for r in results]),
                         np.mean([r["clean"]["accuracy"] for r in results]))
    return max(scores, key=scores.get)


def run_sweep(experiments, seeds, data_root, output, quick=False, image_size=64,
              best_aug=None, overrides=None, dry_run=False) -> dict:
    manifest_path = Path(output) / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    overrides = overrides or {}
    cache: dict = {}

    for experiment in sorted(experiments):
        best_config = None
        if experiment in ("e3", "e4") and best_aug is None:
            if dry_run:
                best_aug = "corruption"
                print("dry run: assuming the best augmentation is 'corruption'")
            else:
                best_aug = best_on_validation(
                    experiment_configs("e1", image_size=image_size), seeds, output)
                print(f"best augmentation on validation: {best_aug}")
        if experiment == "e4":
            candidates = experiment_configs("e3", best_aug, quick=quick, image_size=image_size)
            candidates = {k: {**v, **overrides} for k, v in candidates.items()}
            label = "compact" if dry_run else best_on_validation(candidates, seeds, output)
            best_config = candidates[label]
            print(f"E4 configuration: {label}")

        configs = experiment_configs(experiment, best_aug, best_config, quick, image_size)
        configs = {k: {**v, **overrides} for k, v in configs.items()}
        for label, config in configs.items():
            for seed in seeds:
                seeded = {**config, "seed": seed}
                print(f"[{experiment} {label}] {run_name(seeded)}")
                if dry_run:
                    continue
                size = seeded["image_size"]
                if size not in cache:
                    from src.data import load_split
                    cache[size] = (load_split(data_root, "train", size),
                                   load_eval_data(data_root, "val", size))
                run_dir = train_run(seeded, data_root, output, data=cache[size][0])
                evaluate_run(run_dir, "val", data_root, data=cache[size][1])
        if not dry_run:
            manifest[experiment] = {
                label: [run_name({**config, "seed": s}) for s in seeds]
                for label, config in configs.items()}
            Path(output).mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def final_test(data_root: str, output: str) -> None:
    """Evaluate every run in the manifest on the official test set, once each."""
    manifest_path = Path(output) / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError("No manifest.json: finish the training sweep first")
    manifest = json.loads(manifest_path.read_text())
    runs = sorted({run for labels in manifest.values() for group in labels.values()
                   for run in group})
    cache: dict = {}
    for run in runs:
        run_dir = Path(output) / run
        size = json.loads((run_dir / "config.json").read_text())["image_size"]
        if size not in cache:
            cache[size] = load_eval_data(data_root, "test", size)
        print(f"test: {run}")
        evaluate_run(run_dir, "test", data_root, data=cache[size])


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--quick", action="store_true",
                        help="proposal fallback: 2 seeds, no E4, no head-only")
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--best-aug", choices=CONDITIONS,
                        help="override the validation-based choice used by E3/E4")
    parser.add_argument("--epochs", type=int, help="override epochs (smoke tests only)")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True,
                        help="--no-pretrained is for offline smoke tests only")
    parser.add_argument("--dry-run", action="store_true", help="list runs and exit")
    parser.add_argument("--final-test", action="store_true",
                        help="after selection is frozen: evaluate trained runs on test")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output", default="outputs/runs")
    args = parser.parse_args(argv)

    if args.final_test:
        final_test(args.data_root, args.output)
        return
    experiments = args.experiments or [e for e in EXPERIMENTS if not (args.quick and e == "e4")]
    seeds = args.seeds or (SEEDS[:2] if args.quick else SEEDS)
    overrides = {}
    if args.epochs:
        overrides["epochs"] = args.epochs
    if not args.pretrained:
        overrides["pretrained"] = False
    run_sweep(experiments, seeds, args.data_root, args.output, args.quick, args.image_size,
              args.best_aug, overrides, args.dry_run)


if __name__ == "__main__":
    main()
