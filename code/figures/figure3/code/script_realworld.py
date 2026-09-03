import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

try:
    import wandb
except ImportError:
    wandb = None


# =========================
# Nature-like plot settings
# =========================
MM_TO_INCH = 1 / 25.4

# Nature guide: 183 mm double-column width
FIG_W = 183 * MM_TO_INCH
FIG_H = 78 * MM_TO_INCH   # tuned for 2 x 6 compact panel grid

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6.2,
    "axes.labelsize": 6.8,
    "axes.titlesize": 6.8,
    "xtick.labelsize": 5.8,
    "ytick.labelsize": 5.8,
    "legend.fontsize": 6.0,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "xtick.minor.size": 1.2,
    "ytick.minor.size": 1.2,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# =========================
# Config
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SUBMISSION_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
DATA_DIR = os.path.join(SUBMISSION_DIR, "data")
OUTPUT_DIR = os.path.join(SUBMISSION_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

metric_smooth_window = 5
loss_smooth_window = 5

# Muted, publication-friendly colors
metric_color = "#314E5E"     # muted slate blue
loss_color = "#B07A67"       # muted clay
metric_point_alpha = 0.25
loss_point_alpha = 0.25

selected_metrics = [
    "all_nc1_k2",
    "all_nc2_angle_mean_dist",
    "all_nc2_norm",
    "all_gnc2",
    "all_nc3",
    "all_nc4",
]

metric_titles = {
    "all_nc1_k0": "NC1",
    "all_nc1_k2": "NC1",
    "all_nc2_angle_mean_dist": "NC2-Angle",
    "all_nc2_norm": "NC2-Norm",
    "all_gnc2": "GNC2",
    "all_nc3": "NC3",
    "all_nc4": "NC4",
}

sortable_loss_dict = {
    100: 1.595467522740364, 200: 1.3515520058572292, 300: 1.2309597507119179,
    400: 1.2053682133555412, 500: 1.1244176030158997, 600: 1.103148814290762,
    700: 0.911886915564537, 800: 0.8380277175456285, 900: 0.9111871998757124,
    1000: 0.77007607370615, 1100: 0.6021891795098782, 1200: 0.5964218098670244,
    1300: 0.6252659615129232, 1400: 0.428718569688499, 1500: 0.44662736915051937,
    1600: 0.37192361569032073, 1700: 0.3299158625304699, 1800: 0.302724520675838,
    1900: 0.2629385110922158, 2000: 0.13753897650167346, 2100: 0.14247520407661796,
    2200: 0.14542077807709575, 2300: 0.14393907267367467, 2400: 0.12728982837870717,
    2500: 0.13745499460492283, 2600: 0.07776930904947221, 2700: 0.055691860092338175,
    2800: 0.11303113802568987, 2900: 0.05004534518229775, 3000: 0.0754714690556284,
    3100: 0.0341543989488855, 3200: 0.057424569415161386, 3300: 0.05242121026822133,
    3400: 0.029000163965974934, 3500: 0.039310351057793014, 3600: 0.015634982144547394,
    3700: 0.0323560397955589, 3800: 0.025358254888487863, 3900: 0.03628134271639283,
    4000: 0.029986709589138627,
}

EXPERIMENTS = [
    {
        "name": "Block Stacking",
        "key": "block_stacking",
        "npy_dir": os.path.join(DATA_DIR, "block_stacking_npy"),
        "skip_first_points": 1,
        "loss_source": "wandb",
        "wandb_runs": [
            ("hqi2019-harvard-university/openvla/13rvjb89", 0),
        ],
        "target_steps": list(range(100, 2801, 100)),
    },
    {
        "name": "Tabletop Sorting",
        "key": "sortable",
        "npy_dir": os.path.join(DATA_DIR, "sortable_npy"),
        "skip_first_points": 4,
        "loss_source": "dict",
        "loss_dict": sortable_loss_dict,
    },
]


# =========================
# Helpers
# =========================
def moving_average(y, window=5):
    y = np.asarray(y, dtype=float)
    if len(y) == 0:
        return y
    if window <= 1:
        return y.copy()

    window = min(window, len(y))
    if window % 2 == 0:
        window -= 1
    if window < 1:
        window = 1

    pad = window // 2
    y_pad = np.pad(y, (pad, pad), mode="edge")
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(y_pad, kernel, mode="valid")


def prettify_metric_name(name):
    return metric_titles.get(name, name.replace("_", " "))


def prepare_metric_series(steps, values, skip_first_points=0):
    values = np.asarray(values, dtype=float)
    valid_mask = np.isfinite(steps) & np.isfinite(values)

    x = steps[valid_mask]
    y = values[valid_mask]

    sort_idx = np.argsort(x)
    x = x[sort_idx]
    y = y[sort_idx]

    if skip_first_points > 0:
        x = x[skip_first_points:]
        y = y[skip_first_points:]

    return x, y


def fetch_loss_from_wandb(runs, target_steps):
    if wandb is None:
        raise ImportError("wandb is not installed. Install it or switch this experiment to a local loss_dict.")

    api = wandb.Api()
    target_steps_set = set(target_steps)
    loss_dict = {}

    for run_path, offset in runs:
        run = api.run(run_path)
        for row in run.scan_history(keys=["_step", "train_loss"]):
            step = row.get("_step")
            loss = row.get("train_loss")
            if step is None or loss is None:
                continue

            global_step = step + offset
            if global_step in target_steps_set:
                loss_dict[global_step] = loss

    return loss_dict


def load_experiment(exp):
    plots = np.load(os.path.join(exp["npy_dir"], "plots_dict.npy"), allow_pickle=True).item()
    steps = np.load(os.path.join(exp["npy_dir"], "true_epoch.npy")).astype(float)

    if exp["loss_source"] == "dict":
        loss_dict = exp["loss_dict"]
    elif exp["loss_source"] == "wandb":
        loss_dict = fetch_loss_from_wandb(exp["wandb_runs"], exp["target_steps"])
    else:
        raise ValueError(f"Unknown loss_source: {exp['loss_source']}")

    loss_steps = np.array(sorted(loss_dict.keys()), dtype=float)
    loss_values = np.array([loss_dict[s] for s in loss_steps], dtype=float)

    skip_first_points = exp["skip_first_points"]
    if skip_first_points > 0:
        loss_steps = loss_steps[skip_first_points:]
        loss_values = loss_values[skip_first_points:]

    loss_trend = moving_average(loss_values, window=loss_smooth_window)

    return {
        "name": exp["name"],
        "key": exp["key"],
        "plots": plots,
        "steps": steps,
        "skip_first_points": skip_first_points,
        "loss_steps": loss_steps,
        "loss_values": loss_values,
        "loss_trend": loss_trend,
    }


def get_xticks(xmin, xmax):
    xmax = int(np.ceil(xmax / 500.0) * 500)
    xmin = int(np.floor(xmin / 500.0) * 500)
    ticks = np.arange(max(500, xmin), xmax + 1, 1000)
    if len(ticks) < 2:
        ticks = np.arange(max(500, xmin), xmax + 1, 500)
    return ticks


def robust_limits(y, pad_frac=0.08):
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    if len(y) == 0:
        return None
    lo = np.min(y)
    hi = np.max(y)
    span = hi - lo
    if span == 0:
        span = max(abs(lo), 1.0) * 0.05
    pad = span * pad_frac
    return lo - pad, hi + pad


def set_clean_spines(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.6)
    ax.spines["bottom"].set_linewidth(0.6)


def add_panel_header(ax, title):
    ax.text(
        0.00, 1.02, title,
        transform=ax.transAxes,
        ha="left", va="bottom",
        fontsize=6.8
    )


def make_two_experiment_grid(data_list, save_path_png, save_path_pdf):
    nrows = len(data_list)
    ncols = len(selected_metrics)

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(FIG_W, FIG_H),
        squeeze=False,
        constrained_layout=False
    )

    # Compute row-wise y-limits for each metric for consistency across experiments if desired
    # Here: per-panel limits, but softened using robust padding.

    for row_idx, data in enumerate(data_list):
        for col_idx, metric_key in enumerate(selected_metrics):
            ax1 = axes[row_idx, col_idx]

            if metric_key not in data["plots"]:
                ax1.axis("off")
                continue

            x_metric, y_metric = prepare_metric_series(
                steps=data["steps"],
                values=data["plots"][metric_key],
                skip_first_points=data["skip_first_points"],
            )

            if len(x_metric) == 0 or len(data["loss_steps"]) == 0:
                ax1.axis("off")
                continue

            y_metric_smooth = moving_average(y_metric, window=metric_smooth_window)

            # Metric scatter: smaller and lighter
            ax1.scatter(
                x_metric,
                y_metric,
                s=8,
                color=metric_color,
                alpha=metric_point_alpha,
                linewidths=0,
                zorder=2,
            )

            # Metric trend: main visual signal
            ax1.plot(
                x_metric,
                y_metric_smooth,
                color=metric_color,
                linewidth=1.4,
                solid_capstyle="round",
                zorder=3,
            )

            # Axis cosmetics
            set_clean_spines(ax1)
            ax1.grid(axis="y", color="0.0", alpha=0.06, linewidth=0.5)
            ax1.grid(axis="x", visible=False)
            ax1.tick_params(axis="x", direction="out", pad=1.5)
            ax1.tick_params(axis="y", direction="out", pad=1.5, colors=metric_color)

            xmin = min(np.min(x_metric), np.min(data["loss_steps"]))
            xmax = max(np.max(x_metric), np.max(data["loss_steps"]))
            ax1.set_xlim(xmin - 40, xmax + 40)
            ax1.set_xticks(get_xticks(xmin, xmax))

            metric_ylim = robust_limits(np.r_[y_metric, y_metric_smooth], pad_frac=0.10)
            if metric_ylim is not None:
                ax1.set_ylim(*metric_ylim)

            if row_idx == nrows - 1:
                ax1.set_xlabel("Step")
            else:
                ax1.set_xlabel("")
                ax1.set_xticklabels([])

            if col_idx == 0:
                ax1.set_ylabel(f"{data['name']}\nMetric value")
            else:
                ax1.set_ylabel("")

            # Clean panel headers
            title = prettify_metric_name(metric_key) if row_idx == 0 else ""
            add_panel_header(ax1, title)

            # Secondary axis for training loss
            ax2 = ax1.twinx()
            ax2.scatter(
                data["loss_steps"],
                data["loss_values"],
                s=6,
                color=loss_color,
                alpha=loss_point_alpha,
                linewidths=0,
                zorder=1,
            )
            ax2.plot(
                data["loss_steps"],
                data["loss_trend"],
                color=loss_color,
                linewidth=1.1,
                linestyle=(0, (2.5, 2.5)),
                dash_capstyle="round",
                zorder=1.5,
            )

            ax2.spines["top"].set_visible(False)
            ax2.spines["left"].set_visible(False)
            ax2.spines["right"].set_linewidth(0.6)
            ax2.tick_params(axis="y", direction="out", pad=1.5, colors=loss_color)

            loss_ylim = robust_limits(np.r_[data["loss_values"], data["loss_trend"]], pad_frac=0.10)
            if loss_ylim is not None:
                ax2.set_ylim(*loss_ylim)

            if col_idx == ncols - 1:
                ax2.set_ylabel("Training loss")
            else:
                ax2.set_ylabel("")
                ax2.set_yticklabels([])

    legend_handles = [
        Line2D([0], [0], marker="o", color="none",
               markerfacecolor=metric_color, markeredgecolor="none",
               markersize=3.8, alpha=metric_point_alpha, label="NC points"),
        Line2D([0], [0], color=metric_color, linewidth=1.4, label="NC trend"),
        Line2D([0], [0], marker="o", color="none",
               markerfacecolor=loss_color, markeredgecolor="none",
               markersize=3.8, alpha=loss_point_alpha, label="Loss points"),
        Line2D([0], [0], color=loss_color, linewidth=1.1,
               linestyle=(0, (2.5, 2.5)), label="Loss trend"),
    ]

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=4,
        frameon=False,
        handlelength=1.8,
        handletextpad=0.4,
        columnspacing=1.0,
    )

    plt.subplots_adjust(
        left=0.07,
        right=0.985,
        bottom=0.12,
        top=0.88,
        wspace=0.34,
        hspace=0.28,
    )

    fig.savefig(save_path_png, dpi=600, bbox_inches="tight")
    fig.savefig(save_path_pdf, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    loaded = []
    for exp_cfg in EXPERIMENTS:
        print(f"Loading experiment: {exp_cfg['name']}")
        loaded.append(load_experiment(exp_cfg))

    combined_png = os.path.join(OUTPUT_DIR, "two_experiments_combined_nature_style.png")
    combined_pdf = os.path.join(OUTPUT_DIR, "two_experiments_combined_nature_style.pdf")

    make_two_experiment_grid(
        data_list=loaded,
        save_path_png=combined_png,
        save_path_pdf=combined_pdf,
    )

    print(f"Saved combined figure to: {combined_png}")
    print(f"Saved combined figure to: {combined_pdf}")