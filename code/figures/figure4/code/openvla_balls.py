import os
import h5py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


# ------------------------------------------------------------
# User settings
# ------------------------------------------------------------
GROUPS = [64, 32]                         # row 1, row 2
CHECKPOINTS = [250, 1000, 2000, 26000]   # 4 columns

NUM_TASKS = 10
NUM_EPISODES = 10

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FIGURE4_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
FEATURE_ROOT = os.path.join(FIGURE4_ROOT, "data")

SAVE_PATH = os.path.join(
    FIGURE4_ROOT,
    "output",
    "group32_group64_4checkpoints_nc_geometry_linked_colors.png",
)

SAMPLES_PER_CLASS = 400
RANDOM_SEED = 0

# Subplot spacing controls
SUBPLOT_WSPACE = 0.03
SUBPLOT_HSPACE = 0.03
FIG_LEFT = 0.015
FIG_RIGHT = 0.995
FIG_BOTTOM = 0.02
FIG_TOP = 0.96

# If True, each row shares one PCA fit from the reference checkpoint
USE_SHARED_PCA_PER_GROUP = True
REFERENCE_CHECKPOINT_FOR_PCA = 26000

# If True, write exact spread numbers in each panel.
# Set to False because we will place them with fig.text aligned by row.
SHOW_PANEL_SCALE_INFO = False


# ------------------------------------------------------------
# Plot style
# ------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 9,
    "figure.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ------------------------------------------------------------
# Color map
# ------------------------------------------------------------
def build_linked_color_maps():
    """
    group64 uses 4 parent colors.
    group32 uses 8 child colors, where each consecutive pair shares the same
    hue family as the corresponding group64 bin.

    Mapping:
      group64: 0,1,2,3
      group32: (0,1)->0, (2,3)->1, (4,5)->2, (6,7)->3
    """
    color_map_64 = {
        0: "#4E79A7",  # blue
        1: "#E08B2C",  # orange
        2: "#59A14F",  # green
        3: "#9C6FB6",  # purple
    }

    color_map_32 = {
        0: "#A9C3E3",  # light blue
        1: "#4E79A7",  # blue

        2: "#F1BE84",  # light orange
        3: "#E08B2C",  # orange

        4: "#9ACB92",  # light green
        5: "#59A14F",  # green

        6: "#C9AFDA",  # light purple
        7: "#9C6FB6",  # purple
    }

    return color_map_32, color_map_64


def get_color_map_for_group(group):
    color_map_32, color_map_64 = build_linked_color_maps()
    if group == 32:
        return color_map_32
    if group == 64:
        return color_map_64
    raise ValueError(f"Unsupported group: {group}")


# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------
def load_openvla_features_and_labels(checkpoint, num_tasks=10, num_episodes=10):
    arrays = []
    numbers = []

    for task_id in range(num_tasks):
        for episode_id in range(num_episodes):
            path = os.path.join(
                FEATURE_ROOT,
                f"checkpoint_{checkpoint}_embedding",
                f"model_spatial_env_spatial_task{task_id}_episode{episode_id}.h5",
            )
            try:
                with h5py.File(path, "r") as f:
                    arrays.append(f["embedding"][:])
                    numbers.append(f["logits"][:])
            except Exception:
                print(f"Failed to read {path}, skipping.")
                continue

    if len(arrays) == 0:
        raise ValueError(f"No data loaded for checkpoint {checkpoint}")

    X = np.concatenate(arrays, axis=0)
    logits = np.concatenate(numbers, axis=0)

    # Original token ids -> [0, 255]
    labels = logits.astype(np.int32) - 31744
    return X, labels


def remap_labels_by_group(labels, group):
    labels = np.asarray(labels, dtype=np.int32)
    return labels // group


def subsample_by_class(features, labels, classes, samples_per_class=400, seed=0):
    rng = np.random.default_rng(seed)
    out_X = []
    out_y = []

    for c in classes:
        Xc = features[labels == c]
        if len(Xc) == 0:
            continue

        if len(Xc) > samples_per_class:
            idx = rng.choice(len(Xc), size=samples_per_class, replace=False)
            Xc = Xc[idx]

        out_X.append(Xc)
        out_y.append(np.full(len(Xc), c, dtype=np.int32))

    return np.concatenate(out_X, axis=0), np.concatenate(out_y, axis=0)


def compute_class_means(features, labels, classes):
    means = []
    counts = []

    for c in classes:
        Xc = features[labels == c]
        means.append(Xc.mean(axis=0))
        counts.append(len(Xc))

    means = np.stack(means, axis=0)
    counts = np.array(counts)
    global_mean = means.mean(axis=0, keepdims=True)
    return means, counts, global_mean


def build_checkpoint_projection(checkpoint, group, pca=None):
    X, labels = load_openvla_features_and_labels(
        checkpoint=checkpoint,
        num_tasks=NUM_TASKS,
        num_episodes=NUM_EPISODES,
    )

    grouped_labels = remap_labels_by_group(labels, group=group)
    unique_classes, counts = np.unique(grouped_labels, return_counts=True)
    classes = sorted(unique_classes.tolist())

    print(
        f"group={group}, checkpoint={checkpoint}, "
        f"classes={classes}, counts={counts.tolist()}"
    )

    means, class_counts, global_mean = compute_class_means(X, grouped_labels, classes)

    Xs, ys = subsample_by_class(
        X,
        grouped_labels,
        classes,
        samples_per_class=SAMPLES_PER_CLASS,
        seed=RANDOM_SEED + checkpoint + group,
    )

    if pca is None:
        fit_X = np.concatenate([global_mean, means], axis=0)
        pca = PCA(n_components=2)
        pca.fit(fit_X)

    Xs_proj = pca.transform(Xs)
    means_proj = pca.transform(means)
    global_proj = pca.transform(global_mean)[0]

    return {
        "classes": classes,
        "counts": class_counts,
        "Xs_proj": Xs_proj,
        "ys": ys,
        "means_proj": means_proj,
        "global_proj": global_proj,
        "pca": pca,
    }


def compute_panel_limits(d, pad_ratio=0.08):
    all_x = np.concatenate([
        d["Xs_proj"][:, 0],
        d["means_proj"][:, 0],
        np.array([d["global_proj"][0]]),
    ])
    all_y = np.concatenate([
        d["Xs_proj"][:, 1],
        d["means_proj"][:, 1],
        np.array([d["global_proj"][1]]),
    ])

    xpad = pad_ratio * (all_x.max() - all_x.min() + 1e-8)
    ypad = pad_ratio * (all_y.max() - all_y.min() + 1e-8)
    xlim = (all_x.min() - xpad, all_x.max() + xpad)
    ylim = (all_y.min() - ypad, all_y.max() + ypad)
    return xlim, ylim


def compute_panel_spread_stats(d):
    """
    Return interpretable spread stats in projected space:
    - x_span, y_span: axis-wise ranges of all plotted points
    - r_mean, r_p90: distance-to-global-mean spread metrics
    """
    all_x = np.concatenate([
        d["Xs_proj"][:, 0],
        d["means_proj"][:, 0],
        np.array([d["global_proj"][0]]),
    ])
    all_y = np.concatenate([
        d["Xs_proj"][:, 1],
        d["means_proj"][:, 1],
        np.array([d["global_proj"][1]]),
    ])

    gx, gy = d["global_proj"]
    dx = d["Xs_proj"][:, 0] - gx
    dy = d["Xs_proj"][:, 1] - gy
    r = np.sqrt(dx * dx + dy * dy)

    return {
        "x_span": float(all_x.max() - all_x.min()),
        "y_span": float(all_y.max() - all_y.min()),
        "r_mean": float(r.mean()),
        "r_p90": float(np.percentile(r, 90)),
    }


# ------------------------------------------------------------
# Plot helpers
# ------------------------------------------------------------
def plot_panel(ax, d, title, color_map):
    classes = d["classes"]
    counts = d["counts"]
    Xs_proj = d["Xs_proj"]
    ys = d["ys"]
    means_proj = d["means_proj"]
    global_proj = d["global_proj"]

    # point clouds
    for c in classes:
        mask = ys == c
        pts = Xs_proj[mask]
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            s=12,
            alpha=0.18,
            color=color_map[c],
            linewidths=0,
            zorder=1,
        )

    # skeleton
    gx, gy = global_proj
    for i, c in enumerate(classes):
        mx, my = means_proj[i]
        ax.plot(
            [gx, mx],
            [gy, my],
            color=color_map[c],
            linewidth=1.9,
            alpha=0.95,
            zorder=2,
        )

    # class means
    sizes = 100 + 220 * (counts / counts.max())
    for i, c in enumerate(classes):
        mx, my = means_proj[i]
        ax.scatter(
            [mx],
            [my],
            s=sizes[i],
            color=color_map[c],
            edgecolors="#222222",
            linewidths=0.9,
            zorder=3,
        )
        ax.text(
            mx,
            my,
            str(c),
            fontsize=8,
            ha="center",
            va="center",
            color="black",
            zorder=4,
        )

    # global mean
    ax.scatter(
        [gx],
        [gy],
        s=220,
        marker="*",
        color="white",
        edgecolors="black",
        linewidths=1.0,
        zorder=5,
    )

    ax.set_title(title, pad=2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)


def add_row_aligned_scale_info(fig, axes_row, row_data, fontsize=6.8):
    """
    Place the scale text in figure coordinates so all panels in the same row
    share the same vertical position, similar to the reference script.
    """
    row_y = min(ax.get_position().y0 for ax in axes_row) - 0.028
    row_y = max(row_y, 0.012)

    for ax, d in zip(axes_row, row_data):
        stats = compute_panel_spread_stats(d)
        info_text = (
            f"span: {stats['x_span']:.1f} x {stats['y_span']:.1f}\n"
            f"mean r: {stats['r_mean']:.1f}"
        )

        x = ax.get_position().x0 + 0.004

        fig.text(
            x,
            row_y,
            info_text,
            fontsize=fontsize,
            ha="left",
            va="bottom",
            color="#444444",
            bbox=dict(
                boxstyle="round,pad=0.18",
                facecolor="white",
                edgecolor="none",
                alpha=0.75,
            ),
            zorder=20,
        )


def add_row_side_labels(fig, axes, groups, fontsize=10):
    """Add one label at the left side for each row (e.g., 4 bins, 8 bins)."""
    for row_idx, group in enumerate(groups):
        axes_row = axes[row_idx, :]
        row_left = min(ax.get_position().x0 for ax in axes_row)
        row_y_center = np.mean([
            0.5 * (ax.get_position().y0 + ax.get_position().y1) for ax in axes_row
        ])

        label_x = max(row_left - 0.03, 0.002)
        label_text = f"{256 // group} bins"

        fig.text(
            label_x,
            row_y_center,
            label_text,
            fontsize=fontsize,
            ha="right",
            va="center",
            color="#222222",
        )


def add_top_row_ckpt_labels(fig, axes_top_row, checkpoints, fontsize=9):
    """Place ckpt labels above the first row at one shared vertical position."""
    top_y = max(ax.get_position().y1 for ax in axes_top_row) + 0.008
    top_y = min(top_y, 0.995)

    for ax, ckpt in zip(axes_top_row, checkpoints):
        x = 0.5 * (ax.get_position().x0 + ax.get_position().x1)
        fig.text(
            x,
            top_y,
            f"ckpt {ckpt}",
            fontsize=fontsize,
            ha="center",
            va="bottom",
            color="#222222",
        )


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    save_pdf_path = os.path.splitext(SAVE_PATH)[0] + ".pdf"

    # Build projections row by row
    all_rows = {}

    for group in GROUPS:
        if USE_SHARED_PCA_PER_GROUP:
            X_ref, labels_ref = load_openvla_features_and_labels(
                checkpoint=REFERENCE_CHECKPOINT_FOR_PCA,
                num_tasks=NUM_TASKS,
                num_episodes=NUM_EPISODES,
            )

            grouped_labels_ref = remap_labels_by_group(labels_ref, group=group)
            classes_ref = sorted(np.unique(grouped_labels_ref).tolist())
            means_ref, _, global_mean_ref = compute_class_means(
                X_ref,
                grouped_labels_ref,
                classes_ref,
            )

            fit_X = np.concatenate([global_mean_ref, means_ref], axis=0)
            pca = PCA(n_components=2)
            pca.fit(fit_X)
        else:
            pca = None

        row_data = []
        for ckpt in CHECKPOINTS:
            d = build_checkpoint_projection(
                checkpoint=ckpt,
                group=group,
                pca=pca,
            )
            row_data.append(d)

        all_rows[group] = row_data

    # Plot
    fig, axes = plt.subplots(
        len(GROUPS),
        len(CHECKPOINTS),
        figsize=(3.0 * len(CHECKPOINTS), 3.0 * len(GROUPS)),
        dpi=300,
        gridspec_kw={"wspace": SUBPLOT_WSPACE, "hspace": SUBPLOT_HSPACE},
    )

    if len(GROUPS) == 1:
        axes = np.expand_dims(axes, axis=0)
    if len(CHECKPOINTS) == 1:
        axes = np.expand_dims(axes, axis=1)

    for row_idx, group in enumerate(GROUPS):
        color_map = get_color_map_for_group(group)

        for col_idx, ckpt in enumerate(CHECKPOINTS):
            ax = axes[row_idx, col_idx]
            d = all_rows[group][col_idx]

            title = ""
            plot_panel(ax, d, title=title, color_map=color_map)

            xlim, ylim = compute_panel_limits(d)
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)

    fig.subplots_adjust(
        left=FIG_LEFT,
        right=FIG_RIGHT,
        bottom=FIG_BOTTOM,
        top=FIG_TOP,
        wspace=SUBPLOT_WSPACE,
        hspace=SUBPLOT_HSPACE,
    )

    # Add side labels for each row (4 bins / 8 bins).
    add_row_side_labels(fig, axes, GROUPS, fontsize=10)

    # Add aligned checkpoint labels only above the first row.
    add_top_row_ckpt_labels(fig, axes[0, :], CHECKPOINTS, fontsize=9)

    # Add row-aligned scale text in figure coordinates
    for row_idx, group in enumerate(GROUPS):
        add_row_aligned_scale_info(
            fig,
            axes[row_idx, :],
            all_rows[group],
            fontsize=6.8,
        )

    plt.savefig(SAVE_PATH, dpi=300, bbox_inches="tight")
    plt.savefig(save_pdf_path, bbox_inches="tight")
    plt.close()

    print(f"Saved to {SAVE_PATH}")
    print(f"Saved to {save_pdf_path}")


if __name__ == "__main__":
    main()