import os
import string
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr


# ============================================================
# Nature-style plotting configuration
# ============================================================
FIG_WIDTH = 3.5
FIG_HEIGHT = 2.5

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    'font.size': 10,
    'axes.labelsize': 9,
    'axes.titlesize': 10,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 9,
    'axes.linewidth': 0.5,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
    'xtick.major.size': 3,
    'ytick.major.size': 3,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PANEL_LABELS = list(string.ascii_uppercase)

# ============================================================
# Colors and styles for Panel D
# Muted but still pretty, and less overlapping with ball colors
# ============================================================
COLOR_GRID = "#E3E6EA"
COLOR_SPINE = "#4A4A4A"
COLOR_TEXT = "#2F2F2F"

GROUP_COLOR_MAP = {
    8:  "#3A86A8",  # dusty blue-teal
    16: "#E07A5F",  # soft terracotta
    32: "#7A9E7E",  # muted sage
    64: "#C06C84",  # dusty rose
}

GROUP_STYLE_MAP = {
    8:  {"linestyle": "-",  "marker": "o"},
    16: {"linestyle": "-", "marker": "s"},
    32: {"linestyle": "-", "marker": "^"},
    64: {"linestyle": "-",  "marker": "D"},
}


# ============================================================
# Configuration
# ============================================================
script_dir = os.path.dirname(os.path.abspath(__file__))
figure4_root = os.path.dirname(script_dir)
base_root = os.path.join(figure4_root, "data", "openvla_spatial_combine_token")
group_list = [8, 16, 32, 64]

combined_metric_names = [
    "all_nc1_k2",
    "all_gnc2",
    "all_nc3",
    "all_nc4",
]

combined_metric_display_names = [
    "NC1",
    "GNC2",
    "NC3",
    "NC4",
]

metric_label_map = dict(zip(combined_metric_names, combined_metric_display_names))

save_dir = os.path.join(figure4_root, "output")
os.makedirs(save_dir, exist_ok=True)

save_formats = ("png", "pdf")


# ============================================================
# Helpers
# ============================================================
def save_figure_all_formats(
    fig: plt.Figure,
    output_stem: str,
    bbox_inches: str = "tight",
) -> None:
    for fmt in save_formats:
        fig.savefig(f"{output_stem}.{fmt}", bbox_inches=bbox_inches)


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.5)
    ax.spines["bottom"].set_linewidth(0.5)
    ax.spines["left"].set_color(COLOR_SPINE)
    ax.spines["bottom"].set_color(COLOR_SPINE)

    ax.grid(axis="y", color=COLOR_GRID, linewidth=0.4)
    ax.tick_params(axis="both", which="major", pad=2, colors=COLOR_TEXT)
    ax.xaxis.label.set_color(COLOR_TEXT)
    ax.yaxis.label.set_color(COLOR_TEXT)
    ax.title.set_color(COLOR_TEXT)
    ax.margins(x=0.03, y=0.08)


def get_group_colors(groups: List[int]) -> Dict[int, str]:
    return {g: GROUP_COLOR_MAP.get(g, "#777777") for g in groups}


def get_fit_line(
    x_sorted: np.ndarray,
    y_sorted: np.ndarray,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    if len(x_sorted) < 2:
        return None, None, None

    coeffs = np.polyfit(x_sorted, y_sorted, deg=1)
    x_fit = np.linspace(x_sorted.min(), x_sorted.max(), 200)
    y_fit = np.polyval(coeffs, x_fit)
    return x_fit, y_fit, coeffs


def load_group_data(group_id: int) -> Dict[str, Dict[str, np.ndarray]]:
    npy_dir = os.path.join(base_root, f"figures_group_{group_id}", "npy")

    plots = np.load(os.path.join(npy_dir, "plots_dict.npy"), allow_pickle=True).item()
    task_success = np.load(os.path.join(npy_dir, "task_success.npy"), allow_pickle=True)

    valid_mask = task_success > 0.05
    task_success = task_success[valid_mask]

    sorted_indices = np.argsort(task_success)
    x_sorted = task_success[sorted_indices]

    processed_data = {}
    for metric_name, y in plots.items():
        y_array = np.asarray(y, dtype=float)[valid_mask]
        y_sorted = y_array[sorted_indices]

        processed_data[metric_name] = {
            "x_sorted": x_sorted,
            "y_sorted": y_sorted,
        }

    return processed_data


# ============================================================
# Plotting
# ============================================================
def draw_overlay_plot_for_metric(
    metric_name: str,
    all_group_data: Dict[int, Dict[str, Dict[str, np.ndarray]]],
    group_colors: Dict[int, str],
    display_name: Optional[str] = None,
) -> None:
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT))

    legend_handles = []
    legend_labels = []

    for group_id in group_list:
        if group_id not in all_group_data:
            continue
        if metric_name not in all_group_data[group_id]:
            continue

        x_sorted = all_group_data[group_id][metric_name]["x_sorted"]
        y_sorted = all_group_data[group_id][metric_name]["y_sorted"]
        color = group_colors[group_id]
        style = GROUP_STYLE_MAP[group_id]

        scatter = ax.scatter(
            x_sorted,
            y_sorted,
            s=14,
            alpha=0.55,
            color=color,
            marker=style["marker"],
            edgecolors="white",
            linewidth=0.20,
            zorder=2,
            label=f"{256 // group_id} bins",
        )

        legend_handles.append(scatter)
        legend_labels.append(f"{256 // group_id} bins")

        x_fit, y_fit, coeffs = get_fit_line(x_sorted, y_sorted)
        if x_fit is not None:
            ax.plot(
                x_fit,
                y_fit,
                color=color,
                linewidth=1.4,
                alpha=0.95,
                linestyle=style["linestyle"],
                zorder=3,
            )
            print(
                f"{metric_name}, group {group_id}: "
                f"y = ({coeffs[0]:.6g}) x + ({coeffs[1]:.6g})"
            )

    label = display_name if display_name is not None else metric_name
    ax.set_xlabel("Task success")
    ax.set_ylabel(label)

    style_axes(ax)

    leg = ax.legend(
        legend_handles,
        legend_labels,
        frameon=False,
        ncol=2,
        loc="best",
        handlelength=1.6,
        columnspacing=0.9,
        borderaxespad=0.25,
    )
    for h in leg.legendHandles:
        try:
            h.set_alpha(1.0)
            h.set_sizes([26])
        except Exception:
            pass

    output_stem = os.path.join(save_dir, f"{metric_name}_groups_overlay")
    save_figure_all_formats(fig, output_stem)
    plt.close(fig)


def draw_combined_row_overlay(
    metric_names,
    all_group_data,
    group_colors,
    output_stem,
    display_name_map=None,
):
    available_metrics = [
        m for m in metric_names
        if any(gid in all_group_data and m in all_group_data[gid] for gid in group_list)
    ]

    if not available_metrics:
        print("No valid metrics found.")
        return

    n_panels = len(available_metrics)

    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(FIG_WIDTH * n_panels * 0.92, FIG_HEIGHT),
        constrained_layout=False,
    )

    if n_panels == 1:
        axes = [axes]

    legend_handles = []
    legend_labels = []

    for panel_idx, (ax, metric_name) in enumerate(zip(axes, available_metrics)):
        text_y_offset = 1.05

        for group_id in group_list:
            if group_id not in all_group_data:
                continue
            if metric_name not in all_group_data[group_id]:
                continue

            x_sorted = all_group_data[group_id][metric_name]["x_sorted"]
            y_sorted = all_group_data[group_id][metric_name]["y_sorted"]
            color = group_colors[group_id]
            style = GROUP_STYLE_MAP[group_id]

            scatter = ax.scatter(
                x_sorted,
                y_sorted,
                s=12,
                alpha=0.55,
                color=color,
                marker=style["marker"],
                edgecolors="white",
                linewidth=0.20,
                zorder=2,
            )

            x_fit, y_fit, _ = get_fit_line(x_sorted, y_sorted)
            if x_fit is not None:
                ax.plot(
                    x_fit,
                    y_fit,
                    color=color,
                    linewidth=1.35,
                    alpha=0.95,
                    linestyle=style["linestyle"],
                    zorder=3,
                )

                if len(x_sorted) > 2:
                    r, _ = pearsonr(x_sorted, y_sorted)
                    ax.text(
                        0.02,
                        text_y_offset,
                        f"{256 // group_id} bins: r={r:.2f}",
                        transform=ax.transAxes,
                        fontsize=6,
                        color=COLOR_TEXT,
                        va="top",
                    )
                    text_y_offset -= 0.07

            if panel_idx == 0:
                legend_handles.append(scatter)
                legend_labels.append(f"{256 // group_id} bins")

        panel_title = (
            display_name_map[metric_name]
            if display_name_map and metric_name in display_name_map
            else metric_name.replace("all_", "").replace("_", " ")
        )
        ax.set_title(panel_title, pad=3)

        style_axes(ax)

        if panel_idx == 0:
            ax.set_ylabel("Metric value")
        else:
            ax.set_ylabel("")
        ax.tick_params(axis="y", labelleft=True)
        ax.set_xlabel("Task success")

    fig.subplots_adjust(
        left=0.08,
        right=0.995,
        top=0.90,
        bottom=0.30,
        wspace=0.20,
    )

    leg = fig.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=min(len(legend_labels), 4),
        frameon=False,
        handlelength=1.6,
        columnspacing=0.9,
    )
    for h in leg.legendHandles:
        try:
            h.set_alpha(1.0)
            h.set_sizes([28])
        except Exception:
            pass

    save_figure_all_formats(fig, output_stem)
    plt.close(fig)


# ============================================================
# Main
# ============================================================
def main() -> None:
    all_group_data = {}
    for group_id in group_list:
        try:
            all_group_data[group_id] = load_group_data(group_id)
            print(f"Loaded group {group_id}")
        except Exception as exc:
            print(f"Skipping group {group_id}: {exc}")

    group_colors = get_group_colors(group_list)

    for metric_name in combined_metric_names:
        display_name = metric_label_map.get(metric_name, metric_name)
        draw_overlay_plot_for_metric(
            metric_name=metric_name,
            all_group_data=all_group_data,
            group_colors=group_colors,
            display_name=display_name,
        )

    draw_combined_row_overlay(
        metric_names=combined_metric_names,
        all_group_data=all_group_data,
        group_colors=group_colors,
        output_stem=os.path.join(save_dir, "combined_row_overlay_groups"),
        display_name_map=metric_label_map,
    )

    print(f"Done. Panel D plots saved in: {save_dir}")


if __name__ == "__main__":
    main()