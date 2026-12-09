import os
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Config
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROBOCASA_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
REPOSITORY_ROOT = os.path.abspath(os.path.join(ROBOCASA_ROOT, "..", "..", ".."))
DATA_DIR = os.path.join(REPOSITORY_ROOT, "data", "figures", "robocasa", "data")
OUTPUT_DIR = os.path.join(ROBOCASA_ROOT, "output")

SAVE_STEM = os.path.join(OUTPUT_DIR, "robocasa_data_scaling_geometry_average")

DEMO_FRACS = np.array([0.01, 0.02, 0.05, 0.07, 0.10, 0.50, 0.90, 1.00])

TASKS = [
    {
        "name": "coffee_setup_mug",
        "npy_dir": os.path.join(DATA_DIR, "coffee_setup_mug"),
        "success_rate": np.array([0.05, 0.10, 0.25, 0.50, 0.55, 0.65, 0.80, 0.80]),
    },
    {
        "name": "get_toasted_bread",
        "npy_dir": os.path.join(DATA_DIR, "get_toasted_bread"),
        "success_rate": np.array([0.01, 0.06, 0.15, 0.22, 0.12, 0.36, 0.23, 0.13]),
    },
    {
        "name": "navigate_kitchen",
        "npy_dir": os.path.join(DATA_DIR, "navigate_kitchen"),
        "success_rate": np.array([0.10, 0.20, 0.20, 0.40, 0.50, 0.70, 0.80, 0.80]),
    },
    {
        "name": "all_tasks",
        "npy_dir": os.path.join(DATA_DIR, "all_tasks"),
        "success_rate": np.array([0.03, 0.067, 0.12, 0.18, 0.18, 0.55, 0.64, 0.65]),
    },
]

METRICS = {
    "NC1":  {"key": "all_nc1_k2", "direction": "lower"},
    "GNC2": {"key": "all_gnc2",   "direction": "lower"},
    "NC3":  {"key": "all_nc3",    "direction": "lower"},
    "NC4":  {"key": "all_nc4",    "direction": "higher"},
}

# Soft, print-friendly palette
COLORS = {
    "NC1":  "#6B8CC3",   # soft blue
    "GNC2": "#7FB77E",   # soft green
    "NC3":  "#E3A15A",   # soft orange
    "NC4":  "#C39BD3",   # soft purple
}

GEOMETRY_COLOR = "#2F4B7C"      # deep blue-gray
PERFORMANCE_COLOR = "#5A5A5A"   # soft charcoal
FIT_COLOR = "#A7A9AC"           # light gray

# ============================================================
# Camera-ready style
# ============================================================
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 8,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6,
    "axes.linewidth": 0.55,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.minor.width": 0.45,
    "ytick.minor.width": 0.45,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "xtick.minor.size": 1.8,
    "ytick.minor.size": 1.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

GRID_COLOR = "#E8EAED"
SPINE_COLOR = "#5F6368"


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for side in ["left", "bottom"]:
        ax.spines[side].set_color(SPINE_COLOR)
        ax.spines[side].set_linewidth(0.55)

    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.45)
    ax.grid(axis="x", visible=False)

    ax.tick_params(axis="both", which="major", pad=2, colors="#333333")
    ax.tick_params(axis="both", which="minor", colors="#333333")


def normalize_metric(y, direction):
    y = np.asarray(y, dtype=float)
    ymin, ymax = np.nanmin(y), np.nanmax(y)
    denom = ymax - ymin + 1e-12

    if direction == "lower":
        return (ymax - y) / denom
    if direction == "higher":
        return (y - ymin) / denom

    raise ValueError("direction must be 'lower' or 'higher'")


# ============================================================
# Load NC metrics and average across tasks
# ============================================================
metric_quality_per_task = []
geometry_per_task = []
success_per_task = []

for task in TASKS:
    plots = np.load(os.path.join(task["npy_dir"], "plots_dict.npy"), allow_pickle=True).item()

    metric_quality = {}
    for name, cfg in METRICS.items():
        y = np.asarray(plots[cfg["key"]], dtype=float)
        metric_quality[name] = normalize_metric(y, cfg["direction"])

    geometry_score_task = np.mean(
        np.stack([metric_quality[name] for name in METRICS.keys()], axis=0),
        axis=0,
    )

    metric_quality_per_task.append(metric_quality)
    geometry_per_task.append(geometry_score_task)
    success_per_task.append(np.asarray(task["success_rate"], dtype=float))

metric_quality_avg = {}
for name in METRICS.keys():
    metric_quality_avg[name] = np.mean(
        np.stack([task_metrics[name] for task_metrics in metric_quality_per_task], axis=0),
        axis=0,
    )

geometry_score = np.mean(np.stack(geometry_per_task, axis=0), axis=0)
SUCCESS_RATE = np.mean(np.stack(success_per_task, axis=0), axis=0)

# ============================================================
# Plot
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.05))

# ------------------------------------------------------------
# Data scale -> geometry
# ------------------------------------------------------------
ax = axes[0]

for name in METRICS.keys():
    ax.plot(
        DEMO_FRACS,
        metric_quality_avg[name],
        marker="o",
        markersize=3.0,
        linewidth=1.05,
        color=COLORS[name],
        alpha=0.95,
        label=name,
        zorder=3,
    )

ax.plot(
    DEMO_FRACS,
    geometry_score,
    marker="o",
    markersize=3.8,
    linewidth=1.75,
    color=GEOMETRY_COLOR,
    label="Geometry score",
    zorder=5,
)

ax.set_xscale("log")
ax.set_xlabel("Training data fraction")
ax.set_ylabel("Normalized geometry")
ax.set_title("Data scale to geometry", pad=4)
ax.set_ylim(-0.04, 1.04)
style_ax(ax)

ax.legend(
    frameon=False,
    loc="lower right",
    handlelength=1.45,
    handletextpad=0.45,
    borderaxespad=0.2,
    labelspacing=0.22,
)

# ------------------------------------------------------------
# Data scale -> performance
# ------------------------------------------------------------
ax = axes[1]

ax.plot(
    DEMO_FRACS,
    SUCCESS_RATE,
    marker="o",
    markersize=3.8,
    linewidth=1.65,
    color=GEOMETRY_COLOR,
    zorder=4,
)

ax.set_xscale("log")
ax.set_xlabel("Training data fraction")
ax.set_ylabel("Task success")
ax.set_title("Data scale to performance", pad=4)
ax.set_ylim(0.0, max(0.72, SUCCESS_RATE.max() + 0.05))
style_ax(ax)

# ------------------------------------------------------------
# Geometry -> performance
# ------------------------------------------------------------
ax = axes[2]

ax.scatter(
    geometry_score,
    SUCCESS_RATE,
    s=22,
    color=GEOMETRY_COLOR,
    edgecolor="white",
    linewidth=0.55,
    zorder=4,
)

coef = np.polyfit(geometry_score, SUCCESS_RATE, deg=1)
x_fit = np.linspace(geometry_score.min(), geometry_score.max(), 100)
y_fit = np.polyval(coef, x_fit)

ax.plot(
    x_fit,
    y_fit,
    linewidth=1.05,
    color=FIT_COLOR,
    alpha=0.95,
    zorder=2,
)

r = np.corrcoef(geometry_score, SUCCESS_RATE)[0, 1]
ax.text(
    0.06,
    0.92,
    f"$r={r:.2f}$",
    transform=ax.transAxes,
    ha="left",
    va="top",
    fontsize=7,
    color="#333333",
)

ax.set_xlabel("Geometry score")
ax.set_ylabel("Task success")
ax.set_title("Geometry to performance", pad=4)
ax.set_ylim(0.0, max(0.72, SUCCESS_RATE.max() + 0.05))
ax.set_xlim(geometry_score.min() - 0.04, geometry_score.max() + 0.04)
style_ax(ax)

# ============================================================
# Layout and save
# ============================================================
fig.subplots_adjust(
    left=0.075,
    right=0.995,
    top=0.83,
    bottom=0.27,
    wspace=0.34,
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
fig.savefig(f"{SAVE_STEM}.png", bbox_inches="tight")
fig.savefig(f"{SAVE_STEM}.pdf", bbox_inches="tight")
fig.savefig(f"{SAVE_STEM}.svg", bbox_inches="tight")
plt.close(fig)

print(f"Saved:")
print(f"  {SAVE_STEM}.png")
print(f"  {SAVE_STEM}.pdf")
print(f"  {SAVE_STEM}.svg")