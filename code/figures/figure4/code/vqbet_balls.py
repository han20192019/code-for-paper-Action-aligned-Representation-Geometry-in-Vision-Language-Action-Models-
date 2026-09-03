import os
import h5py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import matplotlib.colors as mcolors
import colorsys


# =========================================================
# Style
# =========================================================

def set_nature_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.size": 10,
        "axes.titlesize": 10,
        "figure.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def adjust_color(color, lightness_scale=1.0, saturation_scale=1.0):
    r, g, b = mcolors.to_rgb(color)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    l = np.clip(l * lightness_scale, 0, 1)
    s = np.clip(s * saturation_scale, 0, 1)
    r2, g2, b2 = colorsys.hls_to_rgb(h, l, s)
    return (r2, g2, b2)


def make_first_row_palette(n):
    # Muted palette for first-level tokens
    base = [
        "#4C78A8",  # blue
        "#F58518",  # orange
        "#54A24B",  # green
        "#E45756",  # red
        "#B279A2",  # purple
        "#72B7B2",  # teal
        "#9D755D",  # brown
        "#BAB0AC",  # gray
    ]
    if n <= len(base):
        return [mcolors.to_rgb(c) for c in base[:n]]

    cmap = plt.get_cmap("tab20")
    return [cmap(i) for i in range(n)]


def make_child_palette(parent_color, n):
    # Explicit, clearly distinct green-family palette
    base = [
        "#BFE8C6",  # pale mint
        "#8FD694",  # soft green
        "#5CCB5F",  # vivid green
        "#A6D854",  # yellow-green
        "#4DAF4A",  # classic green
        "#2E8B57",  # sea green
        "#228B22",  # forest green
        "#145A32",  # dark forest
    ]
    colors = [mcolors.to_rgb(c) for c in base]
    if n <= len(colors):
        return colors[:n]

    cmap = plt.get_cmap("Greens")
    return [cmap(x) for x in np.linspace(0.30, 0.95, n)]


# =========================================================
# Generic data loading
# =========================================================

def load_latents_and_labels(
    checkpoint,
    feature_root,
    num_tasks=10,
    num_episodes=10,
    feature_key="embedding_first",
    label_key="multinomial_logits_first",
):
    arrays = []
    labels = []

    ckpt_dir = os.path.join(feature_root, f"vqbet_saved_feature_model_{checkpoint}")
    if not os.path.isdir(ckpt_dir):
        raise FileNotFoundError(f"Checkpoint dir not found: {ckpt_dir}")

    for task_id in range(num_tasks):
        for episode_id in range(num_episodes):
            path = os.path.join(
                ckpt_dir,
                f"env_libero_spatial_feature_env{task_id}_episode{episode_id}.h5"
            )
            if not os.path.exists(path):
                continue

            with h5py.File(path, "r") as f:
                feat = f[feature_key][:]
                lab = f[label_key][:]

            arrays.append(feat)
            labels.append(lab.astype(np.int32))

    if len(arrays) == 0:
        raise ValueError(f"No feature files found for checkpoint {checkpoint}")

    X = np.concatenate(arrays, axis=0)
    y = np.concatenate(labels, axis=0)
    return X, y


def load_within_group_latents_and_labels(
    checkpoint,
    feature_root,
    chosen_first_logit_value,
    num_tasks=10,
    num_episodes=10,
    feature_key="embedding_second",
    label_key="multinomial_logits_second",
    group_key="multinomial_logits_first",
):
    arrays = []
    labels = []
    groups = []

    ckpt_dir = os.path.join(feature_root, f"vqbet_saved_feature_model_{checkpoint}")
    if not os.path.isdir(ckpt_dir):
        raise FileNotFoundError(f"Checkpoint dir not found: {ckpt_dir}")

    for task_id in range(num_tasks):
        for episode_id in range(num_episodes):
            path = os.path.join(
                ckpt_dir,
                f"env_libero_spatial_feature_env{task_id}_episode{episode_id}.h5"
            )
            if not os.path.exists(path):
                continue

            with h5py.File(path, "r") as f:
                feat = f[feature_key][:]
                lab = f[label_key][:]
                grp = f[group_key][:]

            arrays.append(feat)
            labels.append(lab.astype(np.int32))
            groups.append(grp.astype(np.int32))

    if len(arrays) == 0:
        raise ValueError(f"No feature files found for checkpoint {checkpoint}")

    X = np.concatenate(arrays, axis=0)
    y = np.concatenate(labels, axis=0)
    g = np.concatenate(groups, axis=0)

    mask = (g == chosen_first_logit_value)
    X = X[mask]
    y = y[mask]

    if len(X) == 0:
        raise ValueError(
            f"No samples found for checkpoint {checkpoint}, first_logit={chosen_first_logit_value}"
        )

    return X, y


# =========================================================
# Geometry utilities
# =========================================================

def choose_labels_by_frequency(labels, top_k=8, min_count=50):
    uniq, counts = np.unique(labels, return_counts=True)
    valid = [(u, c) for u, c in zip(uniq, counts) if c >= min_count]
    valid = sorted(valid, key=lambda x: x[1], reverse=True)

    chosen = [u for u, _ in valid[:top_k]]
    chosen_counts = {u: c for u, c in valid[:top_k]}
    return chosen, chosen_counts


def compute_class_means(features, labels, chosen_labels):
    means = []
    counts = []
    for c in chosen_labels:
        Xc = features[labels == c]
        if len(Xc) == 0:
            raise ValueError(f"Chosen label {c} has no samples")
        means.append(Xc.mean(axis=0))
        counts.append(len(Xc))
    means = np.stack(means, axis=0)
    counts = np.array(counts)
    global_mean = means.mean(axis=0, keepdims=True)
    return means, counts, global_mean


def subsample_by_class(features, labels, chosen_labels, samples_per_class=80, seed=0):
    rng = np.random.default_rng(seed)
    out_X = []
    out_y = []
    for c in chosen_labels:
        Xc = features[labels == c]
        if len(Xc) == 0:
            continue
        if len(Xc) > samples_per_class:
            idx = rng.choice(len(Xc), size=samples_per_class, replace=False)
            Xc = Xc[idx]
        out_X.append(Xc)
        out_y.append(np.full(len(Xc), c, dtype=np.int32))
    return np.concatenate(out_X, axis=0), np.concatenate(out_y, axis=0)


def fit_reference_pca(features, labels, chosen_labels, n_components=2, fit_on="means"):
    if fit_on not in ["means", "all"]:
        raise ValueError("fit_on must be 'means' or 'all'")

    if fit_on == "means":
        means, _, global_mean = compute_class_means(features, labels, chosen_labels)
        fit_X = np.concatenate([global_mean, means], axis=0)
    else:
        mask = np.isin(labels, chosen_labels)
        fit_X = features[mask]

    pca = PCA(n_components=n_components)
    pca.fit(fit_X)
    return pca


def project_geometry(features, labels, chosen_labels, pca, samples_per_class=80, seed=0):
    mask = np.isin(labels, chosen_labels)
    X = features[mask]
    y = labels[mask]

    means, counts, global_mean = compute_class_means(X, y, chosen_labels)
    Xs, ys = subsample_by_class(
        X, y, chosen_labels,
        samples_per_class=samples_per_class,
        seed=seed
    )

    Xs_proj = pca.transform(Xs)
    means_proj = pca.transform(means)
    global_proj = pca.transform(global_mean)[0]

    return {
        "Xs_proj": Xs_proj,
        "ys": ys,
        "means_proj": means_proj,
        "counts": counts,
        "global_proj": global_proj,
    }


def compute_shared_limits(projected_list, pad_ratio=0.03):
    all_x = []
    all_y = []
    for d in projected_list:
        all_x.append(d["Xs_proj"][:, 0])
        all_x.append(d["means_proj"][:, 0])
        all_x.append(np.array([d["global_proj"][0]]))
        all_y.append(d["Xs_proj"][:, 1])
        all_y.append(d["means_proj"][:, 1])
        all_y.append(np.array([d["global_proj"][1]]))

    all_x = np.concatenate(all_x)
    all_y = np.concatenate(all_y)

    xpad = pad_ratio * (all_x.max() - all_x.min() + 1e-8)
    ypad = pad_ratio * (all_y.max() - all_y.min() + 1e-8)
    xlim = (all_x.min() - xpad, all_x.max() + xpad)
    ylim = (all_y.min() - ypad, all_y.max() + ypad)
    return xlim, ylim


def compute_panel_spread_stats(data):
    """
    Compute compact spread summaries in projected space so panels with
    different scales remain comparable numerically.
    """
    all_x = np.concatenate([
        data["Xs_proj"][:, 0],
        data["means_proj"][:, 0],
        np.array([data["global_proj"][0]]),
    ])
    all_y = np.concatenate([
        data["Xs_proj"][:, 1],
        data["means_proj"][:, 1],
        np.array([data["global_proj"][1]]),
    ])

    gx, gy = data["global_proj"]
    dx = data["Xs_proj"][:, 0] - gx
    dy = data["Xs_proj"][:, 1] - gy
    r = np.sqrt(dx * dx + dy * dy)

    return {
        "x_span": float(all_x.max() - all_x.min()),
        "y_span": float(all_y.max() - all_y.min()),
        "r_mean": float(r.mean()),
        "r_p90": float(np.percentile(r, 90)),
    }


# =========================================================
# Plotting
# =========================================================

def draw_geometry_panel(
    ax,
    data,
    chosen_labels,
    color_map,
    xlim,
    ylim,
    panel_title=None,
    point_alpha=0.22,
    point_size=12,
    line_width=2.0,
    mean_edge_width=0.8,
    center_color="#222222",
    labels_to_show=None,
    show_scale_info=False,
    scale_info_fontsize=7,
):
    # Sample clouds
    for lab in chosen_labels:
        mask = data["ys"] == lab
        pts = data["Xs_proj"][mask]
        ax.scatter(
            pts[:, 0], pts[:, 1],
            s=point_size,
            alpha=point_alpha,
            color=color_map[lab],
            linewidths=0,
            zorder=1,
        )

    gx, gy = data["global_proj"]

    # Skeleton lines
    for i, lab in enumerate(chosen_labels):
        mx, my = data["means_proj"][i]
        line = ax.plot(
            [gx, mx], [gy, my],
            linewidth=line_width,
            alpha=0.92,
            color=color_map[lab],
            zorder=2,
        )[0]
        line.set_solid_capstyle("round")

    # Mean nodes
    counts = data["counts"].astype(float)
    sizes = 70 + 120 * (counts / counts.max())

    for i, lab in enumerate(chosen_labels):
        mx, my = data["means_proj"][i]
        base_color = color_map[lab]
        edge_color = adjust_color(base_color, lightness_scale=0.65, saturation_scale=1.0)

        # Soft halo
        ax.scatter(
            [mx], [my],
            s=sizes[i] * 1.35,
            color="white",
            alpha=0.90,
            linewidths=0,
            zorder=2.8,
        )

        # Main node
        ax.scatter(
            [mx], [my],
            s=sizes[i],
            color=base_color,
            edgecolors=[edge_color],
            linewidths=mean_edge_width,
            zorder=3,
        )

        # Optional labels
        if labels_to_show is not None and lab in labels_to_show:
            ax.text(
                mx, my, str(lab),
                fontsize=9,
                ha="center",
                va="center",
                color="black",
                zorder=4,
            )

    # Global mean / local center
    ax.scatter(
        [gx], [gy],
        s=130,
        marker="*",
        color=center_color,
        edgecolors="white",
        linewidths=0.6,
        zorder=5,
    )

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    if panel_title is not None:
        ax.set_title(panel_title, fontsize=10, pad=2)

    if show_scale_info:
        stats = compute_panel_spread_stats(data)
        info_text = (
            f"span: {stats['x_span']:.1f} x {stats['y_span']:.1f}\n"
            f"mean r: {stats['r_mean']:.1f}"
        )
        ax.text(
            0.03,
            0.03,
            info_text,
            transform=ax.transAxes,
            fontsize=scale_info_fontsize,
            ha="left",
            va="bottom",
            color="#444444",
            bbox=dict(
                boxstyle="round,pad=0.18",
                facecolor="white",
                edgecolor="none",
                alpha=0.75,
            ),
            zorder=6,
        )


def add_row_aligned_scale_info(fig, axes_row, data_dict, checkpoint_order, fontsize=7):
    # One shared y per row keeps all labels at the same visual height.
    row_y = min(ax.get_position().y0 for ax in axes_row) - 0.028
    row_y = max(row_y, 0.012)

    for j, ckpt in enumerate(checkpoint_order):
        stats = compute_panel_spread_stats(data_dict[ckpt])
        info_text = (
            f"span: {stats['x_span']:.1f} x {stats['y_span']:.1f}\n"
            f"mean r: {stats['r_mean']:.1f}"
        )

        x = axes_row[j].get_position().x0 + 0.004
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


def make_hierarchical_nc_figure(
    global_data_dict,
    within_data_dict,
    global_labels,
    within_labels,
    checkpoint_order,
    chosen_first_logit_value,
    save_path=None,
    fig_title=None,
    figsize=(11.5, 5.4),
    share_limits_across_checkpoints=False,
):
    ncols = len(checkpoint_order)
    fig, axes = plt.subplots(2, ncols, figsize=figsize)
    if ncols == 1:
        axes = np.array(axes).reshape(2, 1)

    # Top-row palette
    global_colors = make_first_row_palette(len(global_labels))
    global_color_map = {lab: global_colors[i] for i, lab in enumerate(global_labels)}

    # Bottom-row palette derived from parent token color
    if chosen_first_logit_value in global_color_map:
        parent_color = global_color_map[chosen_first_logit_value]
    else:
        parent_color = (0.30, 0.60, 0.30)

    within_colors = make_child_palette(parent_color, len(within_labels))
    within_color_map = {lab: within_colors[i] for i, lab in enumerate(within_labels)}

    if share_limits_across_checkpoints:
        global_xlim, global_ylim = compute_shared_limits(
            [global_data_dict[ckpt] for ckpt in checkpoint_order]
        )
        within_xlim, within_ylim = compute_shared_limits(
            [within_data_dict[ckpt] for ckpt in checkpoint_order]
        )
    else:
        global_limits_by_ckpt = {
            ckpt: compute_shared_limits([global_data_dict[ckpt]])
            for ckpt in checkpoint_order
        }
        within_limits_by_ckpt = {
            ckpt: compute_shared_limits([within_data_dict[ckpt]])
            for ckpt in checkpoint_order
        }

    within_center_color = adjust_color(parent_color, lightness_scale=0.65, saturation_scale=0.90)

    for j, ckpt in enumerate(checkpoint_order):
        if share_limits_across_checkpoints:
            g_xlim, g_ylim = global_xlim, global_ylim
            w_xlim, w_ylim = within_xlim, within_ylim
        else:
            g_xlim, g_ylim = global_limits_by_ckpt[ckpt]
            w_xlim, w_ylim = within_limits_by_ckpt[ckpt]

        draw_geometry_panel(
            axes[0, j],
            global_data_dict[ckpt],
            global_labels,
            global_color_map,
            g_xlim,
            g_ylim,
            panel_title=f"ckpt {ckpt // 1000}k",
            center_color="#222222",
            labels_to_show=[15] if j == len(checkpoint_order) - 1 else None,
        )

        draw_geometry_panel(
            axes[1, j],
            within_data_dict[ckpt],
            within_labels,
            within_color_map,
            w_xlim,
            w_ylim,
            panel_title=None,
            center_color=within_center_color,
            point_alpha=0.28,
            point_size=14,
            line_width=2.2,
        )

    # Row labels closer to panels
    axes[0, 0].text(
        -0.10, 0.5, "Level 1",
        transform=axes[0, 0].transAxes,
        ha="center", va="center",
        fontsize=11
    )
    axes[1, 0].text(
        -0.10, 0.5, f"Level 2\n(within token {chosen_first_logit_value})",
        transform=axes[1, 0].transAxes,
        ha="center", va="center",
        fontsize=11
    )

    if fig_title is not None:
        fig.suptitle(fig_title, fontsize=12, y=0.99)
        rect = [0.02, 0.02, 1.00, 0.95]
    else:
        rect = [0.02, 0.02, 1.00, 1.00]

    plt.tight_layout(rect=rect, w_pad=0.15, h_pad=0.85)

    # Keep annotations outside the data area and aligned by row.
    add_row_aligned_scale_info(
        fig,
        axes[0, :],
        global_data_dict,
        checkpoint_order,
        fontsize=7,
    )
    add_row_aligned_scale_info(
        fig,
        axes[1, :],
        within_data_dict,
        checkpoint_order,
        fontsize=7,
    )

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, axes


# =========================================================
# Main
# =========================================================

if __name__ == "__main__":
    set_nature_style()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    figure4_root = os.path.dirname(script_dir)
    feature_root = os.path.join(figure4_root, "data")
    output_dir = os.path.join(figure4_root, "output")
    os.makedirs(output_dir, exist_ok=True)

    checkpoints = [2000, 10000, 30000, 600000]
    reference_checkpoint = 600000
    num_tasks = 10
    num_episodes = 10

    # -----------------------------
    # Global geometry settings
    # -----------------------------
    global_top_k = 16
    global_min_count = 100
    global_samples_per_class = 80
    global_fit_on = "means"

    # manually chosen global labels
    global_labels = [8, 5, 15, 12, 10, 14]

    # -----------------------------
    # Within-group settings
    # -----------------------------
    chosen_first_logit_value = 15
    within_top_k = 8
    within_min_count = 10
    within_samples_per_class = 50
    within_fit_on = "means"

    # manually chosen within-group labels
    within_labels = [4, 13, 7, 8, 2, 5]

    save_path_png = os.path.join(output_dir, "hierarchical_nc_vqbet.png")
    save_path_pdf = os.path.join(output_dir, "hierarchical_nc_vqbet.pdf")

    # -----------------------------
    # Global reference + PCA
    # -----------------------------
    Xg_ref, yg_ref = load_latents_and_labels(
        checkpoint=reference_checkpoint,
        feature_root=feature_root,
        num_tasks=num_tasks,
        num_episodes=num_episodes,
        feature_key="embedding_first",
        label_key="multinomial_logits_first",
    )

    chosen_global_top, chosen_global_counts = choose_labels_by_frequency(
        yg_ref,
        top_k=global_top_k,
        min_count=global_min_count,
    )
    print("Top global labels:", chosen_global_top)

    global_pca = fit_reference_pca(
        Xg_ref, yg_ref,
        chosen_labels=global_labels,
        n_components=2,
        fit_on=global_fit_on,
    )

    global_data_dict = {}
    for ckpt in checkpoints:
        Xg, yg = load_latents_and_labels(
            checkpoint=ckpt,
            feature_root=feature_root,
            num_tasks=num_tasks,
            num_episodes=num_episodes,
            feature_key="embedding_first",
            label_key="multinomial_logits_first",
        )
        uniq = set(np.unique(yg).tolist())
        if not all(lab in uniq for lab in global_labels):
            print(f"Skipping global checkpoint {ckpt}: missing labels")
            continue

        global_data_dict[ckpt] = project_geometry(
            Xg, yg,
            chosen_labels=global_labels,
            pca=global_pca,
            samples_per_class=global_samples_per_class,
            seed=ckpt,
        )

    # -----------------------------
    # Within-group reference + PCA
    # -----------------------------
    Xw_ref, yw_ref = load_within_group_latents_and_labels(
        checkpoint=reference_checkpoint,
        feature_root=feature_root,
        chosen_first_logit_value=chosen_first_logit_value,
        num_tasks=num_tasks,
        num_episodes=num_episodes,
        feature_key="embedding_second",
        label_key="multinomial_logits_second",
        group_key="multinomial_logits_first",
    )

    chosen_within_top, chosen_within_counts = choose_labels_by_frequency(
        yw_ref,
        top_k=within_top_k,
        min_count=within_min_count,
    )
    print("Top within-group labels:", chosen_within_top)

    within_pca = fit_reference_pca(
        Xw_ref, yw_ref,
        chosen_labels=within_labels,
        n_components=2,
        fit_on=within_fit_on,
    )

    within_data_dict = {}
    for ckpt in checkpoints:
        Xw, yw = load_within_group_latents_and_labels(
            checkpoint=ckpt,
            feature_root=feature_root,
            chosen_first_logit_value=chosen_first_logit_value,
            num_tasks=num_tasks,
            num_episodes=num_episodes,
            feature_key="embedding_second",
            label_key="multinomial_logits_second",
            group_key="multinomial_logits_first",
        )
        uniq = set(np.unique(yw).tolist())
        if not all(lab in uniq for lab in within_labels):
            print(f"Skipping within-group checkpoint {ckpt}: missing labels")
            continue

        within_data_dict[ckpt] = project_geometry(
            Xw, yw,
            chosen_labels=within_labels,
            pca=within_pca,
            samples_per_class=within_samples_per_class,
            seed=ckpt,
        )

    # Intersection so top and bottom rows share columns
    valid_checkpoints = [
        ckpt for ckpt in checkpoints
        if ckpt in global_data_dict and ckpt in within_data_dict
    ]
    print("Valid checkpoints:", valid_checkpoints)

    fig, axes = make_hierarchical_nc_figure(
        global_data_dict=global_data_dict,
        within_data_dict=within_data_dict,
        global_labels=global_labels,
        within_labels=within_labels,
        checkpoint_order=valid_checkpoints,
        chosen_first_logit_value=chosen_first_logit_value,
        save_path=save_path_png,
        fig_title=None,
        figsize=(11.5, 5.4),
    )

    plt.savefig(save_path_pdf, bbox_inches="tight")
    plt.show()