import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================================================
# Global plotting config
# =========================================================
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 8,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "figure.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# =========================================================
# Metrics
# =========================================================
METRIC_NAMES = [
    "all_nc1_k2",
    "all_nc2_angle_mean_dist",
    "all_nc2_norm",
    "all_gnc2",
    "all_nc3",
    "all_nc4",
]

METRIC_DISPLAY_NAMES = {
    "all_nc1_k2": "NC1",
    "all_nc2_angle_mean_dist": "NC2-Angle",
    "all_nc2_norm": "NC2-Norm",
    "all_gnc2": "GNC2",
    "all_nc3": "NC3",
    "all_nc4": "NC4",
}

# =========================================================
# Display names
# =========================================================
MODEL_DISPLAY_NAMES = {
    "bet": "BeT",
    "vqbet": "VQ-BeT",
    "openvla": "OpenVLA",
    "openpi": "π0-FAST",
}

LIBERO_TYPES = ["spatial", "object", "goal", "libero_10"]

LIBERO_DISPLAY_NAMES = {
    "goal": "LIBERO-GOAL",
    "object": "LIBERO-OBJECT",
    "spatial": "LIBERO-SPATIAL",
    "libero_10": "LIBERO-LONG",
}

# =========================================================
# Paths and thresholds
# Adjust these if needed.
# =========================================================
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "output")
ANNOTATION_FONT_SIZE = 7
ROW_HEIGHT_SCALE = 0.30
MIN_FIG_HEIGHT = 4.2
COLUMN_WIDTH_SCALE = 0.72
MIN_FIG_WIDTH = 4.6
METRIC_HEADER_FONT_SIZE = 5

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

MODEL_SPECS_TEMPLATE = {
    "bet": {
        "npy_dir_template": os.path.join(DATA_DIR, "bet_{libero_type}"),
        "labels_file": "count_unique_labels.npy",
        "success_threshold": 0.0,
    },
    "vqbet": {
        "npy_dir_template": os.path.join(DATA_DIR, "vqbet_{libero_type}"),
        "labels_file": "count_unique_labels.npy",
        "success_threshold": 0.0,
    },
    "openvla": {
        "npy_dir_template": os.path.join(DATA_DIR, "openvla_{libero_type}"),
        "labels_file": "count_unique_labels.npy",
        "success_threshold": 0.05,
    },
    "openpi": {
        "npy_dir_template": os.path.join(DATA_DIR, "openpi_{libero_type}"),
        "labels_file": "unique_labels.npy",
        "success_threshold": 0.05,
    },
}

# =========================================================
# Helpers
# =========================================================
def compute_correlation(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    n = len(x)
    if n < 2:
        return np.nan, n

    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan, n

    r = np.corrcoef(x, y)[0, 1]
    return r, n


def load_processed_data(npy_dir, success_threshold):
    plots_path = os.path.join(npy_dir, "plots_dict.npy")
    task_success_path = os.path.join(npy_dir, "task_success.npy")

    if not os.path.exists(plots_path):
        raise FileNotFoundError(f"Missing file: {plots_path}")
    if not os.path.exists(task_success_path):
        raise FileNotFoundError(f"Missing file: {task_success_path}")

    plots = np.load(plots_path, allow_pickle=True).item()
    task_success = np.load(task_success_path, allow_pickle=True)

    task_success = np.asarray(task_success, dtype=float)
    valid_mask = task_success > success_threshold
    task_success = task_success[valid_mask]

    processed_data = {}
    for metric_name, y in plots.items():
        y = np.asarray(y, dtype=float)[valid_mask]
        processed_data[metric_name] = {
            "x": task_success,
            "y": y,
        }

    return processed_data


def build_correlation_table():
    results = []

    for model_name, spec in MODEL_SPECS_TEMPLATE.items():
        for libero_type in LIBERO_TYPES:
            npy_dir = spec["npy_dir_template"].format(libero_type=libero_type)
            success_threshold = spec["success_threshold"]

            try:
                processed_data = load_processed_data(npy_dir, success_threshold)
            except Exception as e:
                print(f"[WARNING] Failed to load {model_name} / {libero_type}: {e}")
                for metric_name in METRIC_NAMES:
                    results.append({
                        "model": model_name,
                        "libero_type": libero_type,
                        "metric": metric_name,
                        "r": np.nan,
                        "n": 0,
                        "row_key": f"{MODEL_DISPLAY_NAMES.get(model_name, model_name)} | {LIBERO_DISPLAY_NAMES.get(libero_type, libero_type)}",
                    })
                continue

            for metric_name in METRIC_NAMES:
                if metric_name not in processed_data:
                    r, n = np.nan, 0
                else:
                    x = processed_data[metric_name]["x"]
                    y = processed_data[metric_name]["y"]
                    r, n = compute_correlation(x, y)

                results.append({
                    "model": model_name,
                    "libero_type": libero_type,
                    "metric": metric_name,
                    "r": r,
                    "n": n,
                    "row_key": f"{MODEL_DISPLAY_NAMES.get(model_name, model_name)} | {LIBERO_DISPLAY_NAMES.get(libero_type, libero_type)}",
                })

    return pd.DataFrame(results)


def save_table(df, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    df_out = df.copy()
    df_out["model_display"] = df_out["model"].map(lambda x: MODEL_DISPLAY_NAMES.get(x, x))
    df_out["libero_display"] = df_out["libero_type"].map(lambda x: LIBERO_DISPLAY_NAMES.get(x, x))
    df_out["metric_display"] = df_out["metric"].map(lambda x: METRIC_DISPLAY_NAMES.get(x, x))

    csv_path = os.path.join(output_dir, "correlation_table_all_models_all_libero.csv")
    df_out.to_csv(csv_path, index=False)

    print(f"Saved correlation table to:\n  {csv_path}")


def plot_heatmap(df, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    row_order = []
    for model_name in MODEL_SPECS_TEMPLATE.keys():
        for libero_type in LIBERO_TYPES:
            row_order.append(f"{MODEL_DISPLAY_NAMES.get(model_name, model_name)} | {LIBERO_DISPLAY_NAMES.get(libero_type, libero_type)}")

    col_order = METRIC_NAMES
    col_labels = [METRIC_DISPLAY_NAMES[m] for m in col_order]

    pivot_r = df.pivot(index="row_key", columns="metric", values="r")
    pivot_n = df.pivot(index="row_key", columns="metric", values="n")

    pivot_r = pivot_r.reindex(index=row_order, columns=col_order)
    pivot_n = pivot_n.reindex(index=row_order, columns=col_order)

    fig_height = max(MIN_FIG_HEIGHT, ROW_HEIGHT_SCALE * len(row_order))
    fig_width = max(MIN_FIG_WIDTH, COLUMN_WIDTH_SCALE * len(col_order))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=300)

    im = ax.imshow(
        pivot_r.values,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        aspect="auto",
    )

    ax.set_xticks(np.arange(len(col_order)))
    ax.set_xticklabels(col_labels)
    ax.tick_params(axis="x", labelsize=METRIC_HEADER_FONT_SIZE)
    ax.set_yticks(np.arange(len(row_order)))
    ax.set_yticklabels(row_order)

    # annotate
    for i in range(pivot_r.shape[0]):
        for j in range(pivot_r.shape[1]):
            r_val = pivot_r.values[i, j]
            n_val = pivot_n.values[i, j]

            if np.isnan(r_val):
                text = "NA"
                text_color = "white"
            else:
                text = f"{r_val:.2f}"
                text_color = "white"

            ax.text(
                j, i, text,
                ha="center",
                va="center",
                fontsize=ANNOTATION_FONT_SIZE,
                color=text_color,
            )

    # white cell borders
    ax.set_xticks(np.arange(-0.5, len(col_order), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_order), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)

    # separate models visually with thicker horizontal lines
    n_libero = len(LIBERO_TYPES)
    for k in range(1, len(MODEL_SPECS_TEMPLATE)):
        y = k * n_libero - 0.5
        ax.hlines(y, -0.5, len(col_order) - 0.5, colors="black", linewidth=1.2)

    # style
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)

    #ax.set_title("Correlation between task success and NC metrics", pad=8)
    ax.set_xlabel("")
    ax.set_ylabel("Model | LIBERO dataset")

    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.045)
    cbar.set_label("Pearson correlation (r)")
    cbar.outline.set_linewidth(0.5)

    plt.tight_layout()

    png_path = os.path.join(output_dir, "heatmap_correlation_all_models_all_libero.png")
    pdf_path = os.path.join(output_dir, "heatmap_correlation_all_models_all_libero.pdf")

    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved heatmap to:\n  {png_path}\n  {pdf_path}")


def print_metric_sign_summary(df):
    print("\n========== Metric sign summary ==========")
    for metric_name in METRIC_NAMES:
        vals = df.loc[df["metric"] == metric_name, "r"].dropna().values
        if len(vals) == 0:
            print(f"{METRIC_DISPLAY_NAMES[metric_name]}: no valid values")
            continue

        n_neg = np.sum(vals < 0)
        n_pos = np.sum(vals > 0)
        n_zero = np.sum(vals == 0)

        print(
            f"{METRIC_DISPLAY_NAMES[metric_name]:>10s}: "
            f"{n_neg:2d} negative, {n_pos:2d} positive, {n_zero:2d} zero "
            f"(total={len(vals)})"
        )


def main():
    df = build_correlation_table()
    save_table(df, OUTPUT_DIR)
    plot_heatmap(df, OUTPUT_DIR)
    print_metric_sign_summary(df)

    # Optional: print compact table to terminal
    df_print = df.copy()
    df_print["model"] = df_print["model"].map(lambda x: MODEL_DISPLAY_NAMES.get(x, x))
    df_print["libero_type"] = df_print["libero_type"].map(lambda x: LIBERO_DISPLAY_NAMES.get(x, x))
    df_print["metric"] = df_print["metric"].map(lambda x: METRIC_DISPLAY_NAMES.get(x, x))
    print("\n========== Correlation table ==========")
    print(df_print[["model", "libero_type", "metric", "r", "n"]].to_string(index=False))


if __name__ == "__main__":
    main()