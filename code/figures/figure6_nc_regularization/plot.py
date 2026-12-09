#!/usr/bin/env python3
"""Validate source data and regenerate Figure 6 panels b-d."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA = ROOT / "data/figures/figure6_nc_regularization/source_data.csv"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "generated"
REQUIRED_COLUMNS = {
    "panel",
    "policy",
    "benchmark",
    "figure_task_label",
    "visual_encoder",
    "training_demonstrations",
    "regularization_weight",
    "condition",
    "mean_success_pct",
    "reported_dispersion_pct",
    "dispersion_type",
}


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        rows = list(reader)
    counts = Counter(row["panel"] for row in rows)
    expected = {"b": 30, "c": 8, "d": 16}
    if counts != expected:
        raise ValueError(f"Expected panel row counts {expected}, found {dict(counts)}")
    for row in rows:
        float(row["mean_success_pct"])
        float(row["reported_dispersion_pct"])
    return rows


def values(rows: list[dict[str, str]], panel: str) -> list[dict[str, str]]:
    return [row for row in rows if row["panel"] == panel]


def plot(rows: list[dict[str, str]], output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.1), constrained_layout=True)

    panel_b = values(rows, "b")
    weights = sorted({float(row["regularization_weight"]) for row in panel_b})
    weight_positions = np.arange(len(weights))
    for task in ["SPATIAL", "OBJECT", "GOAL", "LONG", "Mean"]:
        task_rows = sorted(
            (row for row in panel_b if row["figure_task_label"] == task),
            key=lambda row: float(row["regularization_weight"]),
        )
        axes[0].errorbar(
            weight_positions,
            [float(row["mean_success_pct"]) for row in task_rows],
            yerr=[float(row["reported_dispersion_pct"]) for row in task_rows],
            marker="o",
            linewidth=2.2 if task == "Mean" else 1.2,
            label=task,
            capsize=2,
        )
    axes[0].set_title("b  OpenPI (FAST): LIBERO")
    axes[0].set_xlabel("Regularization weight")
    axes[0].set_ylabel("Success rate (%)")
    axes[0].set_xticks(weight_positions, [f"{weight:g}" for weight in weights])
    axes[0].legend(frameon=False, fontsize=8, ncol=2)

    panel_c = values(rows, "c")
    demos = sorted({int(row["training_demonstrations"]) for row in panel_c})
    x = np.arange(len(demos))
    width = 0.36
    colors = {"Baseline": "#8c8c8c", "NC-inspired regularization": "#3b78c8"}
    for offset, condition in [(-width / 2, "Baseline"), (width / 2, "NC-inspired regularization")]:
        condition_rows = sorted(
            (row for row in panel_c if row["condition"] == condition),
            key=lambda row: int(row["training_demonstrations"]),
        )
        axes[1].bar(
            x + offset,
            [float(row["mean_success_pct"]) for row in condition_rows],
            width,
            yerr=[float(row["reported_dispersion_pct"]) for row in condition_rows],
            color=colors[condition],
            label=condition.replace("-inspired regularization", ""),
            capsize=3,
        )
    axes[1].set_title("c  Diffusion policy: LIBERO-GOAL")
    axes[1].set_xlabel("Training demonstrations")
    axes[1].set_xticks(x, demos)
    axes[1].set_ylabel("Success rate (%)")
    axes[1].legend(frameon=False, fontsize=8)

    panel_d = values(rows, "d")
    task_order = ["Peg insertion", "Place cube", "Pull tool", "Long horizon"]
    groups = [(encoder, task) for encoder in ["DINOv2", "ResNet"] for task in task_order]
    x = np.arange(len(groups))
    for offset, condition in [(-width / 2, "Baseline"), (width / 2, "NC-inspired regularization")]:
        lookup = {
            (row["visual_encoder"], row["figure_task_label"]): row
            for row in panel_d
            if row["condition"] == condition
        }
        condition_rows = [lookup[group] for group in groups]
        axes[2].bar(
            x + offset,
            [float(row["mean_success_pct"]) for row in condition_rows],
            width,
            yerr=[float(row["reported_dispersion_pct"]) for row in condition_rows],
            color=colors[condition],
            label=condition.replace("-inspired regularization", ""),
            capsize=2,
        )
    short_tasks = {
        "Peg insertion": "Peg",
        "Place cube": "Place",
        "Pull tool": "Pull",
        "Long horizon": "Long",
    }
    labels = [f"{short_tasks[task]}\n{encoder}" for encoder, task in groups]
    axes[2].set_title("d  Diffusion policy: ManiSkill")
    axes[2].set_ylabel("Success rate (%)")
    axes[2].set_xticks(x, labels)
    axes[2].axvline(3.5, color="black", linewidth=0.8, alpha=0.35)
    axes[2].legend(frameon=False, fontsize=8)

    for axis in axes:
        axis.set_ylim(0, 105)
        axis.grid(axis="y", alpha=0.25)

    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        target = output_dir / f"figure6_bcd.{suffix}"
        fig.savefig(target, dpi=300, bbox_inches="tight")
        print(f"Wrote {target}")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    rows = load_rows(args.data)
    print(f"Validated {len(rows)} rows from {args.data}")
    if not args.validate_only:
        plot(rows, args.output_dir)


if __name__ == "__main__":
    main()
