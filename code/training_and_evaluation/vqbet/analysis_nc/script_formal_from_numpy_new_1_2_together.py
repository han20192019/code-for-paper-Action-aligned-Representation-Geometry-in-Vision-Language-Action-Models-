import numpy as np
import os
import string
import matplotlib.pyplot as plt

# ============================================================
# Nature-style figure settings
# ============================================================
FIG_WIDTH = 3.5
FIG_HEIGHT = 2.625

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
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
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'figure.figsize': (FIG_WIDTH, FIG_HEIGHT),
    'figure.dpi': 300,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

# ============================================================
# Neutral colors for panel B
# ============================================================
LEVEL1_PLOT_COLOR = '#2A9D8F'   # teal
LEVEL2_PLOT_COLOR = '#C76D9B'   # muted magenta
GRID_COLOR = '#E5E7EB'
TEXT_COLOR = '#2B2B2B'
PANEL_LABELS = list(string.ascii_uppercase)

# ============================================================
# Paths
# ============================================================
output_dir_1 = "/n/holylabs/LABS/hankyang_lab/Users/hqi/03_08_2026_vqbet/BAKU_spatial/analysis_nc/figures_1"
output_dir_2 = "/n/holylabs/LABS/hankyang_lab/Users/hqi/03_08_2026_vqbet/BAKU_spatial/analysis_nc/figures_multinomial_2"

panel_b_dir = "/n/holylabs/LABS/hankyang_lab/Users/hqi/03_08_2026_vqbet/BAKU_spatial/analysis_nc/panel_b_neutral"
os.makedirs(panel_b_dir, exist_ok=True)

save_formats = ("png", "pdf")

# ============================================================
# Metric mapping
# ============================================================
metric_pairs = [
    ("all_nc1_k2", "all_nc1_k2", "NC1"),
    ("all_gnc2", "all_gnc2", "GNC2"),
    ("all_nc3", "all_nc3", "NC3"),
    ("all_nc4", "all_nc4", "NC4"),
]

# ============================================================
# Helpers
# ============================================================
def save_figure_all_formats(fig, output_stem, bbox_inches="tight"):
    for fmt in save_formats:
        fig.savefig(f"{output_stem}.{fmt}", bbox_inches=bbox_inches)

def get_fit_curve(x_sorted, y_sorted):
    if len(x_sorted) < 2:
        return None, None, None
    coeffs = np.polyfit(x_sorted, y_sorted, deg=1)
    x_fit = np.linspace(x_sorted.min(), x_sorted.max(), 200)
    y_fit = np.polyval(coeffs, x_fit)
    return x_fit, y_fit, coeffs

def compute_corr(x, y):
    if len(x) < 2:
        return np.nan
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return np.corrcoef(x, y)[0, 1]

def load_and_process_dataset(output_dir):
    npy_dir = os.path.join(output_dir, "npy")

    plots = np.load(os.path.join(npy_dir, "plots_dict.npy"), allow_pickle=True).item()
    task_success = np.load(os.path.join(npy_dir, "task_success.npy"), allow_pickle=True)
    count_unique_labels = np.load(os.path.join(npy_dir, "count_unique_labels.npy"), allow_pickle=True)

    valid_mask = task_success >= 0
    task_success = task_success[valid_mask]
    count_unique_labels = count_unique_labels[valid_mask].astype(int)

    sorted_indices = np.argsort(task_success)
    x_sorted_global = task_success[sorted_indices]
    labels_sorted_global = count_unique_labels[sorted_indices]

    processed_data = {}
    for name, y in plots.items():
        y_array = np.array(y, dtype=float)[valid_mask]
        y_sorted = y_array[sorted_indices]

        processed_data[name] = {
            "x_sorted": x_sorted_global,
            "y_sorted": y_sorted,
            "labels_sorted": labels_sorted_global,
        }

    return processed_data

# ============================================================
# Panel B plotting
# ============================================================
def draw_panel_b_neutral(
    metric_pairs,
    processed_data_1,
    processed_data_2,
    output_stem,
    dataset1_label="Level 1",
    dataset2_label="Level 2",
    dataset1_color=LEVEL1_PLOT_COLOR,
    dataset2_color=LEVEL2_PLOT_COLOR,
    show_stats=True,
):
    available_pairs = []
    for m1, m2, display_name in metric_pairs:
        has_1 = m1 in processed_data_1
        has_2 = m2 in processed_data_2
        if not has_1 and not has_2:
            print(f"Skipping panel '{display_name}': neither '{m1}' nor '{m2}' found.")
            continue
        available_pairs.append((m1, m2, display_name))

    if len(available_pairs) == 0:
        print("No valid metrics found for panel B.")
        return

    n = len(available_pairs)
    fig, axes = plt.subplots(
        1,
        n,
        figsize=(FIG_WIDTH * n * 1.05, FIG_HEIGHT),
        dpi=300,
        constrained_layout=False
    )

    if n == 1:
        axes = [axes]

    legend_handles = []
    legend_labels = []

    for panel_index, (ax, (m1, m2, title)) in enumerate(zip(axes, available_pairs)):
        ax2 = ax.twinx()

        # -----------------------------
        # Level 1
        # -----------------------------
        d1_present = m1 in processed_data_1
        if d1_present:
            d1 = processed_data_1[m1]
            x1 = d1["x_sorted"]
            y1 = d1["y_sorted"]

            sc1 = ax.scatter(
                x1,
                y1,
                color=dataset1_color,
                s=18,
                alpha=0.65,
                marker='o',
                edgecolors='white',
                linewidth=0.25,
                zorder=2,
                label=dataset1_label
            )

            x_fit1, y_fit1, coeffs1 = get_fit_curve(x1, y1)
            if x_fit1 is not None:
                ax.plot(
                    x_fit1,
                    y_fit1,
                    color=dataset1_color,
                    linewidth=1.4,
                    linestyle='-',
                    zorder=3
                )
                print(f"{dataset1_label} | {m1}: y = ({coeffs1[0]:.6g}) x + ({coeffs1[1]:.6g})")

            if panel_index == 0:
                legend_handles.append(sc1)
                legend_labels.append(dataset1_label)

        # -----------------------------
        # Level 2
        # -----------------------------
        d2_present = m2 in processed_data_2
        if d2_present:
            d2 = processed_data_2[m2]
            x2 = d2["x_sorted"]
            y2 = d2["y_sorted"]

            sc2 = ax2.scatter(
                x2,
                y2,
                color=dataset2_color,
                s=18,
                alpha=0.65,
                marker='s',
                edgecolors='white',
                linewidth=0.25,
                zorder=2,
                label=dataset2_label
            )

            x_fit2, y_fit2, coeffs2 = get_fit_curve(x2, y2)
            if x_fit2 is not None:
                ax2.plot(
                    x_fit2,
                    y_fit2,
                    color=dataset2_color,
                    linewidth=1.6,
                    linestyle='-',
                    zorder=3
                )
                print(f"{dataset2_label} | {m2}: y = ({coeffs2[0]:.6g}) x + ({coeffs2[1]:.6g})")

            if panel_index == 0:
                legend_handles.append(sc2)
                legend_labels.append(dataset2_label)

        # -----------------------------
        # Axes styling
        # -----------------------------
        ax.set_title(title, pad=4)
        ax.set_xlabel("Task success")

        ax.set_ylabel(dataset1_label, color=TEXT_COLOR)
        ax2.set_ylabel(dataset2_label, color=TEXT_COLOR)

        ax.tick_params(axis='x', colors=TEXT_COLOR)
        ax.tick_params(axis='y', colors=TEXT_COLOR)
        ax2.tick_params(axis='y', colors=TEXT_COLOR)

        ax.spines['left'].set_color(TEXT_COLOR)
        ax2.spines['right'].set_color(TEXT_COLOR)
        ax.spines['bottom'].set_color(TEXT_COLOR)

        ax.spines['top'].set_visible(False)
        ax2.spines['top'].set_visible(False)

        ax.grid(axis='y', color=GRID_COLOR, linewidth=0.4, alpha=0.8)
        ax.margins(x=0.03, y=0.08)
        ax2.margins(x=0.03, y=0.08)

        # -----------------------------
        # Stats
        # -----------------------------
        if show_stats:
            stats_lines = []

            if d1_present:
                r1 = compute_corr(x1, y1)
                if np.isnan(r1):
                    stats_lines.append(f"{dataset1_label}: n={len(x1)}")
                else:
                    stats_lines.append(f"{dataset1_label}: r={r1:.2f}")

            if d2_present:
                r2 = compute_corr(x2, y2)
                if np.isnan(r2):
                    stats_lines.append(f"{dataset2_label}: n={len(x2)}")
                else:
                    stats_lines.append(f"{dataset2_label}: r={r2:.2f}")

            if stats_lines:
                ax.text(
                    0.03,
                    0.97,
                    "\n".join(stats_lines),
                    transform=ax.transAxes,
                    va='top',
                    ha='left',
                    fontsize=8,
                    color=TEXT_COLOR,
                    bbox=dict(
                        boxstyle='round,pad=0.18',
                        facecolor='white',
                        edgecolor='none',
                        alpha=0.9
                    )
                )

    fig.subplots_adjust(bottom=0.28, wspace=0.62)

    if legend_handles:
        fig.legend(
            legend_handles,
            legend_labels,
            loc='lower center',
            ncol=2,
            frameon=False,
            bbox_to_anchor=(0.5, -0.01)
        )

    save_figure_all_formats(fig, output_stem)
    plt.close(fig)

# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    processed_data_1 = load_and_process_dataset(output_dir_1)
    processed_data_2 = load_and_process_dataset(output_dir_2)

    draw_panel_b_neutral(
        metric_pairs=metric_pairs,
        processed_data_1=processed_data_1,
        processed_data_2=processed_data_2,
        output_stem=os.path.join(panel_b_dir, "panel_b_neutral"),
        dataset1_label="Level 1",
        dataset2_label="Level 2",
        dataset1_color=LEVEL1_PLOT_COLOR,
        dataset2_color=LEVEL2_PLOT_COLOR,
        show_stats=True,
    )

    print(f"Panel B plotting complete. Files saved in: {panel_b_dir}")