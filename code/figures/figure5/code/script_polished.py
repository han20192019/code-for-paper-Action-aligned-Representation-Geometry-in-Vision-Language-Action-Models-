#!/usr/bin/env python3
"""
Create a publication-ready perturbation figure for VLA latent-geometry analysis.

This script combines closed-loop task success, action-token accuracy, and neural
collapse metrics across four latent interventions:
    1. isotropic noise
    2. within-class expansion
    3. between-class compression
    4. geometry-preserving projection

The visual style is tuned for a Nature/Nature Machine Intelligence-style figure:
larger fonts, thicker curves, clearer panel labels, colorblind-safe colors, and
cleaner spacing.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D


# =============================================================================
# Paths and experiment configuration
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
FIGURE5_ROOT = SCRIPT_DIR.parent
DATA_DIR = FIGURE5_ROOT / "data"
OUTPUT_DIR = FIGURE5_ROOT / "output"


@dataclass(frozen=True)
class PerturbationConfig:
    name: str
    data_dir: Path
    x_key: str
    display_name: str


CONFIGS: tuple[PerturbationConfig, ...] = (
    PerturbationConfig(
        name="isotropic_noise",
        display_name="Isotropic noise",
        data_dir=DATA_DIR / "isotropic_noise",
        x_key="sigma",
    ),
    PerturbationConfig(
        name="within_class",
        display_name="Within-class expansion",
        data_dir=DATA_DIR / "within_class",
        x_key="alpha",
    ),
    PerturbationConfig(
        name="between_class",
        display_name="Between-class compression",
        data_dir=DATA_DIR / "between_class",
        x_key="beta",
    ),
    PerturbationConfig(
        name="projection",
        display_name="Geometry-preserving projection",
        data_dir=DATA_DIR / "projection",
        x_key="lam",
    ),
)

METRICS: tuple[tuple[str, str], ...] = (
    ("accuracy", "Action prediction"),
    ("fixed_nc1_k2", "NC1"),
    ("fixed_gnc2", "GNC2"),
    ("fixed_nc3", "NC3"),
    ("fixed_nc4", "NC4"),
)

METHOD_ORDER = tuple(cfg.display_name for cfg in CONFIGS)

# Okabe-Ito-inspired colorblind-safe palette.
METHOD_COLORS = {
    "Isotropic noise": "#0072B2",
    "Within-class expansion": "#E69F00",
    "Between-class compression": "#009E73",
    "Geometry-preserving projection": "#CC79A7",
}

# Quantile-based clipping is used only for visualization. Raw values are preserved
# through small outlier annotations at the clipping boundary.
DISPLAY_BOUNDS = {
    "NC1": {"upper_q": 0.90},
    "GNC2": {"lower_q": 0.05},
    "NC3": {"upper_q": 0.95},
}

LOG_METRICS = {"NC1"}
SYMLINTHRESH = {"NC1": 1e-3}

DEFAULT_OUTPUT_STEM = OUTPUT_DIR / "combined_score_accuracy_nc_style_withnorm"


# Closed-loop task success values.
# Format: (intervention key, raw intervention parameter, success rate).
SCORE_RESULTS = [
    ("between_class", 0.0, 0.00),
    ("between_class", 0.2, 0.00),
    ("between_class", 0.4, 0.38),
    ("between_class", 0.6, 0.70),
    ("between_class", 0.8, 0.77),
    ("between_class", 1.0, 0.68),
    ("projection", 0.0, 0.77),
    ("projection", 0.1, 0.75),
    ("projection", 0.25, 0.74),
    ("projection", 0.5, 0.72),
    ("projection", 0.75, 0.73),
    ("projection", 1.0, 0.69),
    ("rd", 0.0, 0.72),
    ("rd", 0.5, 0.78),
    ("rd", 1.0, 0.75),
    ("rd", 5.0, 0.72),
    ("rd", 10.0, 0.00),
    ("rd", 20.0, 0.00),
    ("withinclass", 1.0, 0.72),
    ("withinclass", 1.1, 0.74),
    ("withinclass", 1.25, 0.72),
    ("withinclass", 1.5, 0.58),
    ("withinclass", 2.0, 0.10),
    ("withinclass", 3.0, 0.00),
]

SCORE_TO_DISPLAY = {
    "rd": "Isotropic noise",
    "withinclass": "Within-class expansion",
    "between_class": "Between-class compression",
    "projection": "Geometry-preserving projection",
}

SCORE_ORDER = ("rd", "withinclass", "between_class", "projection")


# =============================================================================
# Figure style
# =============================================================================

# Centralized visual constants.
LINE_WIDTH = 1.8
MARKER_SIZE = 4.2
OUTLIER_MARKER_SIZE = 22
GRID_COLOR = "#F1F1F1"
SPINE_COLOR = "#333333"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "figure.dpi": 300,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def style_axis(ax: Axes) -> None:
    """Apply clean Nature-style axis formatting."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.8)
        ax.spines[side].set_color(SPINE_COLOR)

    # Very light grid: improves readability without dominating the data.
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.35)
    ax.tick_params(axis="both", which="major", pad=2.5)


def add_panel_label(ax: Axes, label: str) -> None:
    """Add bold panel labels a-f."""
    ax.text(
        -0.17,
        1.10,
        label,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
        ha="left",
    )


# =============================================================================
# Data utilities
# =============================================================================

def load_array(npy_dir: Path, name: str) -> np.ndarray:
    """Load one .npy array and raise a useful error if it is missing."""
    path = Path(npy_dir) / f"{name}.npy"
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return np.load(path)


def orient_perturbation_axis(x_raw: np.ndarray, x_key: str) -> np.ndarray:
    """
    Orient x so that left-to-right always means stronger intervention.

    For between-class compression, the saved beta parameter decreases the
    perturbation strength as beta increases, so we plot 1 - beta.
    """
    x = np.asarray(x_raw, dtype=float).copy()
    if x_key == "beta":
        x = 1.0 - x
    return x


def normalize_to_unit_interval(x: np.ndarray) -> np.ndarray:
    """Normalize an array to [0, 1], ignoring NaNs/Infs for the range."""
    x = np.asarray(x, dtype=float)
    finite = np.isfinite(x)
    if not np.any(finite):
        return np.zeros_like(x, dtype=float)

    x_min = np.min(x[finite])
    x_max = np.max(x[finite])
    denom = x_max - x_min
    if denom < 1e-12:
        return np.zeros_like(x, dtype=float)

    return (x - x_min) / denom


def short_sci(value: float) -> str:
    """Compact scientific notation for clipped outlier labels."""
    if value == 0:
        return "0"

    exponent = int(math.floor(math.log10(abs(value))))
    coefficient = value / (10**exponent)

    if abs(coefficient) >= 10:
        coefficient /= 10
        exponent += 1

    return f"{coefficient:.1f}e{exponent}"


def get_display_bounds(
    metric_label: str,
    arrays: Iterable[np.ndarray],
) -> tuple[float | None, float | None]:
    """Compute optional visualization-only clipping bounds."""
    cfg = DISPLAY_BOUNDS.get(metric_label)
    if cfg is None:
        return None, None

    finite_values = []
    for array in arrays:
        values = np.asarray(array, dtype=float).ravel()
        finite_values.append(values[np.isfinite(values)])

    finite = np.concatenate(finite_values) if finite_values else np.array([])
    if finite.size == 0:
        return None, None

    lower = np.quantile(finite, cfg["lower_q"]) if "lower_q" in cfg else None
    upper = np.quantile(finite, cfg["upper_q"]) if "upper_q" in cfg else None

    if lower is not None and upper is not None and lower >= upper:
        return None, None

    return lower, upper


def apply_metric_scale(ax: Axes, metric_label: str) -> None:
    """Apply metric-specific y-axis scaling."""
    if metric_label in LOG_METRICS:
        ax.set_yscale("symlog", linthresh=SYMLINTHRESH[metric_label])


# =============================================================================
# Plotting utilities
# =============================================================================

def annotate_clipped_values(
    ax: Axes,
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    y_anchor: float,
    *,
    is_upper: bool,
) -> None:
    """Annotate values that have been clipped for display."""
    x_vals = np.asarray(x_vals, dtype=float)
    y_vals = np.asarray(y_vals, dtype=float)

    if x_vals.size == 0:
        return

    order = np.argsort(x_vals)
    sorted_x = x_vals[order]
    sorted_y = y_vals[order]

    level = 0
    previous_x = None

    for x_i, y_i in zip(sorted_x, sorted_y):
        if previous_x is not None and abs(x_i - previous_x) < 0.09:
            level += 1
        else:
            level = 0
        previous_x = x_i

        dx = -5 if level % 2 == 0 else 5
        dy_base = 6 if is_upper else -8
        dy_step = 5 * min(level, 3)
        dy = dy_base + dy_step if is_upper else dy_base - dy_step

        ax.annotate(
            short_sci(float(y_i)),
            (x_i, y_anchor),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            va="bottom" if is_upper else "top",
            fontsize=6,
            bbox={
                "boxstyle": "round,pad=0.13",
                "fc": "white",
                "ec": "none",
                "alpha": 0.80,
            },
            clip_on=False,
            zorder=5,
        )


def normalize_closed_loop_scores(
    records: list[tuple[str, float, float]],
) -> dict[str, dict[str, np.ndarray]]:
    """Normalize intervention strengths independently for each closed-loop curve."""
    grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)

    for intervention_key, parameter, score in records:
        parameter = float(parameter)

        # Closed-loop between-class values are stored as beta.
        # Stronger between-class compression is 1 - beta.
        if intervention_key == "between_class":
            parameter = 1.0 - parameter

        grouped[intervention_key].append((parameter, float(score)))

    normalized = {}
    for intervention_key, values in grouped.items():
        values = sorted(values, key=lambda item: item[0])
        params = np.array([item[0] for item in values], dtype=float)
        scores = np.array([item[1] for item in values], dtype=float)

        normalized[intervention_key] = {
            "x": normalize_to_unit_interval(params),
            "score": scores,
        }

    return normalized


def plot_closed_loop_panel(ax: Axes) -> None:
    """Plot closed-loop task success."""
    normalized = normalize_closed_loop_scores(SCORE_RESULTS)

    for intervention_key in SCORE_ORDER:
        if intervention_key not in normalized:
            continue

        display_name = SCORE_TO_DISPLAY[intervention_key]
        x = normalized[intervention_key]["x"]
        score = normalized[intervention_key]["score"]

        ax.plot(
            x,
            score,
            marker="o",
            markersize=MARKER_SIZE,
            linewidth=LINE_WIDTH,
            color=METHOD_COLORS[display_name],
            label=display_name,
        )

    ax.set_title("Task success", pad=4)
    ax.set_xlabel("Intervention strength")
    ax.set_ylabel("Success rate")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.02, 1.02)
    ax.margins(x=0.03, y=0.08)
    style_axis(ax)


def plot_metric_panel(
    ax: Axes,
    metric_key: str,
    metric_label: str,
    display_bounds: dict[str, tuple[float | None, float | None]],
) -> None:
    """Plot one metric panel across all perturbation methods."""
    lower, upper = display_bounds[metric_label]

    for cfg in CONFIGS:
        x_raw = load_array(cfg.data_dir, cfg.x_key).astype(float)
        y_raw = load_array(cfg.data_dir, metric_key).astype(float)

        x = normalize_to_unit_interval(orient_perturbation_axis(x_raw, cfg.x_key))
        y_plot = np.clip(
            y_raw,
            lower if lower is not None else -np.inf,
            upper if upper is not None else np.inf,
        )

        ax.plot(
            x,
            y_plot,
            marker="o",
            markersize=MARKER_SIZE,
            linewidth=LINE_WIDTH,
            color=METHOD_COLORS[cfg.display_name],
            label=cfg.display_name,
        )

        if upper is not None:
            upper_mask = y_raw > upper
            if np.any(upper_mask):
                ax.scatter(
                    x[upper_mask],
                    np.full(np.sum(upper_mask), upper),
                    marker="^",
                    s=OUTLIER_MARKER_SIZE,
                    color=METHOD_COLORS[cfg.display_name],
                    zorder=4,
                )
                annotate_clipped_values(
                    ax,
                    x[upper_mask],
                    y_raw[upper_mask],
                    upper,
                    is_upper=True,
                )

        if lower is not None:
            lower_mask = y_raw < lower
            if np.any(lower_mask):
                ax.scatter(
                    x[lower_mask],
                    np.full(np.sum(lower_mask), lower),
                    marker="v",
                    s=OUTLIER_MARKER_SIZE,
                    color=METHOD_COLORS[cfg.display_name],
                    zorder=4,
                )
                annotate_clipped_values(
                    ax,
                    x[lower_mask],
                    y_raw[lower_mask],
                    lower,
                    is_upper=False,
                )

    ax.set_title(metric_label, pad=4)
    ax.set_xlabel("Intervention strength")
    ax.set_ylabel("Metric value")
    ax.margins(x=0.03, y=0.08)
    apply_metric_scale(ax, metric_label)
    style_axis(ax)


def build_legend_handles() -> list[Line2D]:
    """Create legend handles matching the plotted curves."""
    return [
        Line2D(
            [0],
            [0],
            color=METHOD_COLORS[name],
            marker="o",
            linewidth=LINE_WIDTH,
            markersize=MARKER_SIZE,
            label=name,
        )
        for name in METHOD_ORDER
    ]


def make_combined_figure(save_stem: str | Path | None = None) -> Path:
    """Create and save the combined perturbation figure."""
    metric_to_all_y = {}

    for metric_key, metric_label in METRICS:
        metric_to_all_y[metric_label] = [
            load_array(cfg.data_dir, metric_key).astype(float) for cfg in CONFIGS
        ]

    display_bounds = {
        metric_label: get_display_bounds(metric_label, arrays)
        for metric_label, arrays in metric_to_all_y.items()
    }

    metric_key_by_label = {label: key for key, label in METRICS}

    fig, axes = plt.subplots(3, 2, figsize=(7.2, 8.2))
    axes_flat = axes.ravel()

    plot_closed_loop_panel(axes_flat[0])
    plot_metric_panel(
        axes_flat[1],
        metric_key_by_label["Action prediction"],
        "Action prediction",
        display_bounds,
    )
    plot_metric_panel(axes_flat[2], metric_key_by_label["NC1"], "NC1", display_bounds)
    plot_metric_panel(axes_flat[3], metric_key_by_label["GNC2"], "GNC2", display_bounds)
    plot_metric_panel(axes_flat[4], metric_key_by_label["NC3"], "NC3", display_bounds)
    plot_metric_panel(axes_flat[5], metric_key_by_label["NC4"], "NC4", display_bounds)

    for panel_label, ax in zip("abcdef", axes_flat):
        add_panel_label(ax, panel_label)

    fig.legend(
        handles=build_legend_handles(),
        labels=METHOD_ORDER,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.022),
        columnspacing=1.6,
        handlelength=2.4,
        handletextpad=0.6,
    )

    fig.subplots_adjust(
        left=0.095,
        right=0.99,
        top=0.965,
        bottom=0.115,
        hspace=0.55,
        wspace=0.42,
    )

    output_stem = Path(save_stem) if save_stem is not None else DEFAULT_OUTPUT_STEM
    output_stem.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(f"{output_stem}.png", bbox_inches="tight")
    fig.savefig(f"{output_stem}.pdf", bbox_inches="tight")
    plt.close(fig)

    return output_stem


if __name__ == "__main__":
    output = make_combined_figure()
    print(f"Saved combined figure: {output}.png")
    print(f"Saved combined figure: {output}.pdf")
