"""Table 1, learning curves, Figures 1-2, per-class and failure-case analysis, H1-H3."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.augment import TEST_CORRUPTIONS, corrupt, corruption_key
from src.data import CLASS_NAMES, NUM_CLASSES
from src.evaluate import load_eval_data
from src.metrics import confusion, per_class_recall

FOCUS = ("blur_2", "noise_0.1")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def load_group(runs_dir: Path, names: list[str], split: str) -> list[dict]:
    group = []
    for name in names:
        run_dir = runs_dir / name
        result = run_dir / f"eval_{split}.json"
        if not result.exists():
            raise RuntimeError(f"Missing {result}. Evaluate the {split} split first.")
        group.append({
            "dir": run_dir, "eval": read_json(result),
            "summary": read_json(run_dir / "summary.json"),
            "history": read_json(run_dir / "history.json"),
        })
    return group


def values(group: list[dict], key: str) -> np.ndarray:
    getters = {
        "clean": lambda r: r["eval"]["clean"]["accuracy"],
        "macro_f1": lambda r: r["eval"]["clean"]["macro_f1"],
        "mca": lambda r: r["eval"]["mean_corrupted_accuracy"],
        "gap": lambda r: r["eval"]["robustness_gap"],
        "seconds": lambda r: r["summary"]["training_seconds"],
        "epochs_run": lambda r: r["summary"]["epochs_run"],
    }
    return np.array([getters[key](r) for r in group], dtype=float)


def mean_std(array: np.ndarray, scale: float = 1.0) -> str:
    std = array.std(ddof=1) if len(array) > 1 else 0.0
    return f"{array.mean() * scale:.2f} ± {std * scale:.2f}"


def convergence(group: list[dict]) -> tuple[float, str]:
    """Mean epochs to 95% validation accuracy; infinite if any seed never got there."""
    reached = [r["summary"]["epochs_to_95"] for r in group]
    done = [e for e in reached if e is not None]
    if len(done) < len(reached):
        return float("inf"), f"not reached ({len(done)}/{len(reached)} seeds did)"
    return float(np.mean(done)), mean_std(np.array(done, dtype=float))


def write_table(groups: dict, out: Path) -> None:
    columns = ["Experiment", "Configuration", "Seeds", "Clean acc (%)", "Macro-F1 (%)",
               "mCA (%)", "Robustness gap (pts)", "Parameters", "Trainable",
               "Training time (min)", "Epochs run", "Epochs to 95% val"]
    rows = []
    for experiment, labels in groups.items():
        for label, group in labels.items():
            summary = group[0]["summary"]
            rows.append([
                experiment.upper(), label, len(group),
                mean_std(values(group, "clean"), 100), mean_std(values(group, "macro_f1"), 100),
                mean_std(values(group, "mca"), 100), mean_std(values(group, "gap"), 100),
                f"{summary['parameters']:,}", f"{summary['trainable_parameters']:,}",
                mean_std(values(group, "seconds"), 1 / 60),
                mean_std(values(group, "epochs_run")), convergence(group)[1],
            ])
    with (out / "table1.csv").open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows([columns, *rows])
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    (out / "table1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_learning_curves(groups: dict, out: Path) -> None:
    panels = [("train_loss", "Train loss"), ("val_loss", "Validation loss"),
              ("train_accuracy", "Train accuracy"), ("val_accuracy", "Validation accuracy")]
    for experiment, labels in groups.items():
        figure, axes = plt.subplots(2, 2, figsize=(11, 8))
        for color, (label, group) in enumerate(labels.items()):
            for axis, (key, title) in zip(axes.flat, panels):
                for seed_index, run in enumerate(group):
                    curve = run["history"][key]
                    axis.plot(range(1, len(curve) + 1), curve, color=f"C{color}", alpha=0.7,
                              label=label if seed_index == 0 else None)
                axis.set(title=title, xlabel="Epoch")
        axes[0, 0].legend()
        figure.suptitle(f"{experiment.upper()} learning curves (one line per seed)")
        figure.tight_layout()
        figure.savefig(out / f"learning_curves_{experiment}.png", dpi=150)
        plt.close(figure)


def plot_severity(labels: dict, title: str, path: Path) -> None:
    """Accuracy against corruption severity; severity 0 is the clean set."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for axis, kind in zip(axes, ("blur", "noise")):
        severities = [s for k, s in TEST_CORRUPTIONS if k == kind]
        for marker, (label, group) in zip("os^Dv", labels.items()):
            table = np.array([
                [r["eval"]["clean"]["accuracy"]]
                + [r["eval"]["corruptions"][corruption_key(kind, s)] for s in severities]
                for r in group])
            error = table.std(axis=0, ddof=1) if len(group) > 1 else np.zeros(table.shape[1])
            axis.errorbar([0, *severities], table.mean(axis=0) * 100, yerr=error * 100,
                          marker=marker, capsize=3, label=label)
        axis.set(title=f"Gaussian {kind}", xlabel="sigma (0 = clean)")
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend()
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def summed_confusion(group: list[dict], split: str, key: str) -> np.ndarray:
    total = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for run in group:
        preds = np.load(run["dir"] / f"preds_{split}.npz")
        total += confusion(preds["targets"], preds[f"pred_{key}"])
    return total


def error_analysis(group: list[dict], split: str, out: Path) -> None:
    """Figure 2, most confused pairs and recall of the 10 worst classes."""
    figure, axes = plt.subplots(1, 2, figsize=(18, 8))
    pairs_rows, recall_rows = [], []
    for axis, key in zip(axes, FOCUS):
        matrix = summed_confusion(group, split, key)
        rates = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        errors = rates.copy()
        np.fill_diagonal(errors, 0)
        image = axis.imshow(errors, cmap="magma_r", vmin=0)
        top = np.argsort(errors, axis=None)[::-1][:8]
        for rank, flat in enumerate(top, start=1):
            true, predicted = np.unravel_index(flat, errors.shape)
            if errors[true, predicted] == 0:
                break
            axis.scatter(predicted, true, s=140, facecolors="none", edgecolors="tab:blue")
            axis.annotate(str(rank), (predicted + 0.8, true - 0.8), color="tab:blue")
            pairs_rows.append([key, rank, CLASS_NAMES[true], CLASS_NAMES[predicted],
                               int(matrix[true, predicted]), f"{errors[true, predicted]:.3f}"])
        axis.set(title=f"{key}: off-diagonal error rate (top pairs circled)",
                 xlabel="Predicted class", ylabel="True class")
        figure.colorbar(image, ax=axis, fraction=0.046)
    figure.tight_layout()
    figure.savefig(out / "figure2_confusion.png", dpi=150)
    plt.close(figure)

    keys = ["clean", *(corruption_key(*c) for c in TEST_CORRUPTIONS)]
    recalls = {k: per_class_recall(summed_confusion(group, split, k)) for k in keys}
    mean_corrupted = np.mean([recalls[k] for k in keys[1:]], axis=0)
    for key, recall in [("clean", recalls["clean"]), *((k, recalls[k]) for k in FOCUS),
                        ("mean_corrupted", mean_corrupted)]:
        for rank, index in enumerate(np.argsort(recall)[:10], start=1):
            recall_rows.append([key, rank, int(index), CLASS_NAMES[index],
                                f"{recall[index]:.3f}"])

    for name, header, rows in [
        ("confused_pairs.csv",
         ["condition", "rank", "true", "predicted", "count", "rate"], pairs_rows),
        ("worst_classes.csv",
         ["condition", "rank", "class_id", "class", "recall"], recall_rows),
    ]:
        with (out / name).open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerows([header, *rows])


def failure_cases(group: list[dict], split: str, data: dict, out: Path) -> None:
    """Galleries of confident mistakes, plus accuracy by sign size and brightness."""
    preds = np.load(group[0]["dir"] / f"preds_{split}.npz")  # first seed
    targets = preds["targets"]
    brightness = data["images"].float().mean(dim=(1, 2, 3)).numpy() / 255
    size = data["roi_sizes"].min(dim=1).values.numpy()
    slices = [
        ("size <25px", size < 25), ("size 25-49px", (size >= 25) & (size < 50)),
        ("size >=50px", size >= 50), ("dark <0.2", brightness < 0.2),
        ("medium 0.2-0.4", (brightness >= 0.2) & (brightness < 0.4)),
        ("bright >=0.4", brightness >= 0.4),
    ]
    rows = []
    for key in ("clean", *FOCUS):
        correct = preds[f"pred_{key}"] == targets
        for label, mask in slices:
            if mask.any():
                rows.append([key, label, int(mask.sum()), f"{correct[mask].mean():.3f}"])

        wrong = np.flatnonzero(~correct)
        wrong = wrong[np.argsort(preds[f"conf_{key}"][wrong])[::-1][:20]]
        figure, axes = plt.subplots(4, 5, figsize=(14, 12))
        for axis in axes.flat:
            axis.axis("off")
        for axis, index in zip(axes.flat, wrong):
            image = data["images"][index:index + 1].float() / 255
            if key != "clean":
                kind, severity = key.split("_")
                image = corrupt(image, kind, float(severity), start_index=int(index))
            axis.imshow(image[0].permute(1, 2, 0).numpy())
            axis.set_title(
                f"#{index} {size[index]}px\ntrue: {CLASS_NAMES[targets[index]]}\n"
                f"pred: {CLASS_NAMES[preds[f'pred_{key}'][index]]} "
                f"({preds[f'conf_{key}'][index]:.2f})", fontsize=8)
        figure.suptitle(f"Most confident failures: {key}")
        figure.tight_layout()
        figure.savefig(out / f"failures_{key}.png", dpi=130)
        plt.close(figure)
    with (out / "accuracy_by_size_brightness.csv").open("w", newline="") as handle:
        csv.writer(handle).writerows([["condition", "slice", "images", "accuracy"], *rows])


def verdict(passed: bool) -> str:
    return "SUPPORTED" if passed else "NOT SUPPORTED"


def check_hypotheses(groups: dict) -> str:
    """Apply the 'Evidence of success' rules from the proposal."""
    lines = []
    mean = lambda group, key: values(group, key).mean()  # noqa: E731
    if "e1" in groups:
        base, aware = groups["e1"]["geometric"], groups["e1"]["corruption"]
        gain = mean(aware, "mca") - mean(base, "mca")
        drop = mean(base, "clean") - mean(aware, "clean")
        std = max(values(g, "mca").std(ddof=1) if len(g) > 1 else np.nan for g in (base, aware))
        passed = gain >= 0.05 and drop <= 0.01 and gain > 2 * std
        lines.append(f"H1 {verdict(passed)}: mCA gain {gain * 100:.2f} pts (need >= 5), "
                     f"clean drop {drop * 100:.2f} pts (need <= 1), 2x seed std "
                     f"{2 * std * 100:.2f} pts (larger of the two conditions)")
    if "e2" in groups:
        e2 = groups["e2"]
        full = e2["full"]
        clean_drop = {k: mean(full, "clean") - mean(e2[k], "clean")
                      for k in ("no_bn", "no_dropout")}
        epochs = {k: convergence(e2[k])[0] for k in ("no_bn", "no_dropout")}
        widening = {k: mean(e2[k], "gap") - mean(full, "gap")
                    for k in ("no_bn", "no_dropout", "no_weight_decay")}
        first = (clean_drop["no_bn"] > clean_drop["no_dropout"]
                 or epochs["no_bn"] > epochs["no_dropout"])
        second = max(widening["no_dropout"], widening["no_weight_decay"]) > widening["no_bn"]
        lines.append(
            f"H2 {verdict(first and second)}: clean drop BN {clean_drop['no_bn'] * 100:.2f} vs "
            f"dropout {clean_drop['no_dropout'] * 100:.2f} pts; epochs to 95% without BN "
            f"{epochs['no_bn']:.1f} vs without dropout {epochs['no_dropout']:.1f}; gap widening "
            + ", ".join(f"{k} {v * 100:+.2f}" for k, v in widening.items()))
    if "e3" in groups:
        cnn, resnet = groups["e3"]["compact"], groups["e3"]["resnet18_full"]
        clean = mean(resnet, "clean") - mean(cnn, "clean")
        mca = mean(resnet, "mca") - mean(cnn, "mca")
        lines.append(f"H3 {verdict(clean > 0 and clean > mca)}: ResNet-18 advantage "
                     f"{clean * 100:+.2f} pts clean, {mca * 100:+.2f} pts mCA")
        lines.append(f"Pipeline targets: compact clean {mean(cnn, 'clean') * 100:.2f}% "
                     f"(target 97), ResNet-18 {mean(resnet, 'clean') * 100:.2f}% (target 98.5)")
    return "\n\n".join(lines) + "\n"


def build_report(runs_dir="outputs/runs", out="outputs/report", split="test",
                 data_root="data") -> Path:
    runs_dir, out = Path(runs_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = read_json(runs_dir / "manifest.json")
    groups = {
        experiment: {label: load_group(runs_dir, names, split)
                     for label, names in labels.items()}
        for experiment, labels in sorted(manifest.items())}

    write_table(groups, out)
    plot_learning_curves(groups, out)
    if "e1" in groups:
        plot_severity(groups["e1"], "Augmentation conditions (compact CNN)",
                      out / "figure1b_augmentation.png")
    if "e3" in groups:
        plot_severity(groups["e3"], "Accuracy vs corruption severity by model",
                      out / "figure1_models.png")

    # Detailed error analysis uses the model that is best on VALIDATION.
    candidates = groups.get("e3") or groups.get("e1") or next(iter(groups.values()))
    val_mca = {label: np.mean([read_json(r["dir"] / "eval_val.json")
                               ["mean_corrupted_accuracy"] for r in group])
               for label, group in candidates.items()}
    best = max(val_mca, key=val_mca.get)
    size = read_json(candidates[best][0]["dir"] / "config.json")["image_size"]
    data = load_eval_data(data_root, split, size)
    if "roi_sizes" not in data:  # validation subset: recover sizes from the train cache
        from src.data import load_split, track_split
        full = load_split(data_root, "train", size)
        _, index = track_split(full["labels"], full["tracks"])
        data["roi_sizes"] = full["roi_sizes"][index]
    error_analysis(candidates[best], split, out)
    failure_cases(candidates[best], split, data, out)

    header = (f"# Hypothesis checks ({split} split)\n\n"
              f"Error analysis model (best validation mCA): {best}\n\n")
    (out / "hypotheses.md").write_text(header + check_hypotheses(groups), encoding="utf-8")
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default="outputs/runs")
    parser.add_argument("--out", default="outputs/report")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--data-root", default="data")
    args = parser.parse_args(argv)
    print(f"report written to {build_report(args.runs, args.out, args.split, args.data_root)}")


if __name__ == "__main__":
    main()
