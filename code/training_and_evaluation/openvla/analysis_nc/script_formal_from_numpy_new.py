import h5py
import numpy as np
import os
from collections import defaultdict
from glob import glob
import re
import string
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors

# --- Nature Portfolio Style Configuration ---
# Single column width in Nature is typically 89 mm (~3.5 inches)
FIG_WIDTH = 3.5
FIG_HEIGHT = 2.625  # A standard 4:3 aspect ratio

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 7,
    'axes.labelsize': 7,
    'axes.titlesize': 8,
    'xtick.labelsize': 6,
    'ytick.labelsize': 6,
    'legend.fontsize': 6,
    'axes.linewidth': 0.5,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
    'xtick.major.size': 3,
    'ytick.major.size': 3,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'figure.figsize': (FIG_WIDTH, FIG_HEIGHT),
    'figure.dpi': 300,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

# Nature-friendly color palette
COLOR_SCATTER = '#2b7bba'
COLOR_FIT = '#d7191c'
COLOR_FIT_BAND = '#f6c7bf'
COLOR_GRID = '#d9dde3'
PANEL_LABELS = list(string.ascii_uppercase)

# --- Data Loading ---
output_dir = "/n/holylabs/LABS/hankyang_lab/Users/hqi/02_12_2026_openvla/libero_object_result/analysis_nc/figures"
npy_dir = os.path.join(output_dir, "npy")

plots = np.load(os.path.join(npy_dir, "plots_dict.npy"), allow_pickle=True).item()
task_success = np.load(os.path.join(npy_dir, "task_success.npy"), allow_pickle=True)
count_unique_labels = np.load(os.path.join(npy_dir, "count_unique_labels.npy"), allow_pickle=True)
true_epoch = np.load(os.path.join(npy_dir, "true_epoch.npy"), allow_pickle=True)

# Keep only points with task_success > 0.2
valid_mask = task_success > 0.0
task_success = task_success[valid_mask]
count_unique_labels = count_unique_labels[valid_mask].astype(int)

# --- Output Directories ---
save_formats = ("png", "pdf")

def save_figure_all_formats(fig, output_stem, bbox_inches="tight"):
    for fmt in save_formats:
        fig.savefig(f"{output_stem}.{fmt}", bbox_inches=bbox_inches)

dirs = {
    "scatter": f"{output_dir}_scatter",
    "approx_curve": f"{output_dir}_approx_curve",
    "approx_line": f"{output_dir}_approx_line",
    "combined": f"{output_dir}_combined",
}
for d in dirs.values():
    os.makedirs(d, exist_ok=True)

# --- Metrics for combined row plots ---
combined_metric_names = [
    "all_nc1_k2",
    "all_nc2_angle_mean_dist",
    "all_nc2_norm",
    "all_nc3",
    "all_nc4",
]

# --- Custom display names for combined row plots ---
# Must have the same length and order as combined_metric_names
combined_metric_display_names = [
    "NC1",
    "NC2 angle mean dist",
    "NC2 norm",
    "NC3",
    "NC4",
]

if len(combined_metric_names) != len(combined_metric_display_names):
    raise ValueError("combined_metric_names and combined_metric_display_names must have the same length.")

# Optional: build a mapping for convenience
combined_metric_label_map = dict(zip(combined_metric_names, combined_metric_display_names))


def get_scatter_coloring(labels_sorted):
    unique_labels = np.unique(labels_sorted)
    if len(unique_labels) == 1:
        palette = np.array([[43 / 255, 123 / 255, 186 / 255, 1.0]])
    else:
        cmap = plt.get_cmap('viridis', len(unique_labels))
        palette = cmap(np.linspace(0.35, 0.9, len(unique_labels)))
    cmap = mcolors.ListedColormap(palette)
    label_to_index = {label: idx for idx, label in enumerate(unique_labels)}
    color_indices = np.array([label_to_index[label] for label in labels_sorted])
    norm = mcolors.BoundaryNorm(np.arange(len(unique_labels) + 1) - 0.5, cmap.N)
    return unique_labels, cmap, color_indices, norm


def get_linear_fit_with_band(x_sorted, y_sorted):
    if len(x_sorted) < 2:
        return None

    coeffs = np.polyfit(x_sorted, y_sorted, deg=1)
    x_fit = np.linspace(x_sorted.min(), x_sorted.max(), 200)
    y_fit = np.polyval(coeffs, x_fit)

    y_pred = np.polyval(coeffs, x_sorted)
    residuals = y_sorted - y_pred
    dof = len(x_sorted) - 2

    if dof > 0:
        s_err = np.sqrt(np.sum(residuals ** 2) / dof)
        sxx = np.sum((x_sorted - x_sorted.mean()) ** 2)
        if sxx > 0:
            ci = 1.96 * s_err * np.sqrt(1.0 / len(x_sorted) + ((x_fit - x_sorted.mean()) ** 2) / sxx)
        else:
            ci = np.zeros_like(x_fit)
    else:
        ci = np.zeros_like(x_fit)

    if np.std(x_sorted) > 0 and np.std(y_sorted) > 0:
        correlation = np.corrcoef(x_sorted, y_sorted)[0, 1]
    else:
        correlation = 0.0

    return {
        'coeffs': coeffs,
        'x_fit': x_fit,
        'y_fit': y_fit,
        'ci_low': y_fit - ci,
        'ci_high': y_fit + ci,
        'correlation': correlation,
        'n_points': len(x_sorted),
    }


def get_fit_curve(x_sorted, y_sorted, mode):
    """
    Returns x_fit, y_fit for:
      - mode='line'  : linear fit
      - mode='curve' : quadratic fit if >=3 points, else linear
    """
    if len(x_sorted) < 2:
        return None, None, None

    if mode == "line":
        deg = 1
    elif mode == "curve":
        deg = 2 if len(x_sorted) >= 3 else 1
    else:
        return None, None, None

    coeffs = np.polyfit(x_sorted, y_sorted, deg=deg)
    x_fit = np.linspace(x_sorted.min(), x_sorted.max(), 200)
    y_fit = np.polyval(coeffs, x_fit)
    return x_fit, y_fit, coeffs


def draw_single_plot(name, x_sorted, y_sorted, labels_sorted, dirs):
    clean_name = name.replace("_", " ").capitalize()

    fig, ax = plt.subplots()

    unique_labels, cmap, color_indices, norm = get_scatter_coloring(labels_sorted)

    scatter = ax.scatter(
        x_sorted,
        y_sorted,
        c=color_indices,
        cmap=cmap,
        norm=norm,
        marker='o',
        s=20,
        alpha=0.9,
        edgecolors='white',
        linewidth=0.25,
        zorder=2
    )

    ax.set_xlabel("Task success")
    ax.set_ylabel(clean_name)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', color=COLOR_GRID, linewidth=0.4, alpha=0.7)
    ax.margins(x=0.03, y=0.08)

    cbar = fig.colorbar(scatter, ax=ax, pad=0.02)
    cbar.set_label('Count unique labels')
    cbar.set_ticks(np.arange(len(unique_labels)))
    cbar.set_ticklabels(unique_labels)

    # 1. Save scatter only
    save_figure_all_formats(fig, f"{dirs['scatter']}/{name}")

    # 2. Save approx curve
    x_fit_curve, y_fit_curve, coeffs_curve = get_fit_curve(x_sorted, y_sorted, mode="curve")
    if x_fit_curve is not None:
        if len(coeffs_curve) == 3:
            print(f"{name} (Curve): y = ({coeffs_curve[0]:.6g}) x^2 + ({coeffs_curve[1]:.6g}) x + ({coeffs_curve[2]:.6g})")
        else:
            print(f"{name} (Curve): y = ({coeffs_curve[0]:.6g}) x + ({coeffs_curve[1]:.6g})")

        curve_line, = ax.plot(
            x_fit_curve,
            y_fit_curve,
            color=COLOR_FIT,
            linewidth=1.5,
            zorder=3
        )
        save_figure_all_formats(fig, f"{dirs['approx_curve']}/{name}")
        curve_line.remove()

    # 3. Save approx line
    x_fit_line, y_fit_line, coeffs_line = get_fit_curve(x_sorted, y_sorted, mode="line")
    if x_fit_line is not None:
        print(f"{name} (Line): y = ({coeffs_line[0]:.6g}) x + ({coeffs_line[1]:.6g})")

        line_plot, = ax.plot(
            x_fit_line,
            y_fit_line,
            color=COLOR_FIT,
            linewidth=1.5,
            zorder=3
        )
        save_figure_all_formats(fig, f"{dirs['approx_line']}/{name}")
        line_plot.remove()

    plt.close(fig)


def generate_all_single_plots(plots, task_success, count_unique_labels, valid_mask, dirs):
    processed_data = {}

    sorted_indices = np.argsort(task_success)
    x_sorted_global = task_success[sorted_indices]
    labels_sorted_global = count_unique_labels[sorted_indices]

    for name, y in plots.items():
        y_array = np.array(y, dtype=float)[valid_mask]
        y_sorted = y_array[sorted_indices]

        processed_data[name] = {
            "x_sorted": x_sorted_global,
            "y_sorted": y_sorted,
            "labels_sorted": labels_sorted_global,
        }

        draw_single_plot(
            name=name,
            x_sorted=x_sorted_global,
            y_sorted=y_sorted,
            labels_sorted=labels_sorted_global,
            dirs=dirs
        )

    return processed_data


def draw_combined_row_plot(metric_names, processed_data, mode, output_stem, display_name_map=None):
    """
    mode:
        - "scatter"
        - "line"
        - "curve"

    display_name_map:
        dict like
        {
            "all_nc1_k2": "NC1 (k=2)",
            ...
        }
    """
    available_metrics = [m for m in metric_names if m in processed_data]

    if len(available_metrics) == 0:
        print(f"No valid metrics found for combined plot: {metric_names}")
        return

    n = len(available_metrics)

    fig, axes = plt.subplots(
        1,
        n,
        figsize=(FIG_WIDTH * n * 0.95, FIG_HEIGHT),
        dpi=300,
        constrained_layout=False
    )

    if n == 1:
        axes = [axes]

    last_scatter = None
    last_unique_labels = None

    for panel_index, (ax, name) in enumerate(zip(axes, available_metrics)):
        data = processed_data[name]
        x_sorted = data["x_sorted"]
        y_sorted = data["y_sorted"]
        labels_sorted = data["labels_sorted"]

        unique_labels, cmap, color_indices, norm = get_scatter_coloring(labels_sorted)

        scatter = ax.scatter(
            x_sorted,
            y_sorted,
            c=color_indices,
            cmap=cmap,
            norm=norm,
            marker='o',
            s=20,
            alpha=0.9,
            edgecolors='white',
            linewidth=0.25,
            zorder=2
        )

        if mode in ("line", "curve"):
            if mode == "line":
                fit_result = get_linear_fit_with_band(x_sorted, y_sorted)
                if fit_result is not None:
                    ax.fill_between(
                        fit_result['x_fit'],
                        fit_result['ci_low'],
                        fit_result['ci_high'],
                        color=COLOR_FIT_BAND,
                        alpha=0.35,
                        linewidth=0,
                        zorder=1
                    )
                    ax.plot(
                        fit_result['x_fit'],
                        fit_result['y_fit'],
                        color=COLOR_FIT,
                        linewidth=1.4,
                        zorder=3
                    )
                    ax.text(
                        0.04,
                        0.96,
                        f"r = {fit_result['correlation']:.2f}\nn = {fit_result['n_points']}",
                        transform=ax.transAxes,
                        va='top',
                        ha='left',
                        fontsize=5.5,
                        color='#30353b',
                        bbox=dict(boxstyle='round,pad=0.18', facecolor='white', edgecolor='none', alpha=0.9)
                    )
            else:
                x_fit, y_fit, _ = get_fit_curve(x_sorted, y_sorted, mode=mode)
                if x_fit is not None:
                    ax.plot(
                        x_fit,
                        y_fit,
                        color=COLOR_FIT,
                        linewidth=1.4,
                        zorder=3
                    )

        if display_name_map is not None and name in display_name_map:
            panel_title = display_name_map[name]
        else:
            panel_title = name.replace("all_", "").replace("_", " ")

        ax.set_title(panel_title, pad=4)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis='y', color=COLOR_GRID, linewidth=0.4, alpha=0.7)
        ax.margins(x=0.03, y=0.08)
        ax.text(
            -0.18,
            1.05,
            PANEL_LABELS[panel_index],
            transform=ax.transAxes,
            fontsize=8,
            fontweight='bold',
            va='bottom',
            ha='left'
        )

        last_scatter = scatter
        last_unique_labels = unique_labels

    fig.subplots_adjust(bottom=0.24, wspace=0.28)
    fig.supxlabel("Task success", y=0.08)

    cbar = fig.colorbar(last_scatter, ax=axes, pad=0.01, shrink=0.9)
    cbar.set_label("Count unique labels")
    cbar.set_ticks(np.arange(len(last_unique_labels)))
    cbar.set_ticklabels(last_unique_labels)
    cbar.outline.set_linewidth(0.4)

    save_figure_all_formats(fig, output_stem)
    plt.close(fig)


# --- Main execution ---
processed_data = generate_all_single_plots(
    plots=plots,
    task_success=task_success,
    count_unique_labels=count_unique_labels,
    valid_mask=valid_mask,
    dirs=dirs
)


draw_combined_row_plot(
    metric_names=combined_metric_names,
    processed_data=processed_data,
    mode="scatter",
    output_stem=os.path.join(dirs["combined"], "combined_row_no_curve"),
    display_name_map=combined_metric_label_map
)

draw_combined_row_plot(
    metric_names=combined_metric_names,
    processed_data=processed_data,
    mode="line",
    output_stem=os.path.join(dirs["combined"], "combined_row_line"),
    display_name_map=combined_metric_label_map
)

draw_combined_row_plot(
    metric_names=combined_metric_names,
    processed_data=processed_data,
    mode="curve",
    output_stem=os.path.join(dirs["combined"], "combined_row_approx_curve"),
    display_name_map=combined_metric_label_map
)

print("Plotting complete. Individual and combined PNG/PDF graphics saved to output directories.")