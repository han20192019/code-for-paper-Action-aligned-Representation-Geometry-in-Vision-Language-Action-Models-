import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors


for LIBERO_TYPE in ["goal", "object", "spatial", "libero_10"]:
	FIG_WIDTH = 3.5
	FIG_HEIGHT = 2.625

	plt.rcParams.update({
		"font.family": "sans-serif",
		"font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
		"font.size": 10,
		"axes.labelsize": 10,
		"axes.titlesize": 11,
		"xtick.labelsize": 9,
		"ytick.labelsize": 9,
		"legend.fontsize": 9,
		"axes.linewidth": 0.5,
		"xtick.major.width": 0.5,
		"ytick.major.width": 0.5,
		"xtick.major.size": 3,
		"ytick.major.size": 3,
		"xtick.direction": "out",
		"ytick.direction": "out",
		"figure.dpi": 300,
		"pdf.fonttype": 42,
		"ps.fonttype": 42,
	})

	COLOR_FIT = "#d7191c"
	COLOR_FIT_BAND = "#f6c7bf"
	COLOR_GRID = "#d9dde3"

	METRIC_NAMES = [
		"all_nc1_k2",
		"all_nc2_angle_mean_dist",
		"all_nc2_norm",
		"all_gnc2",
		"all_nc3",
		"all_nc4",
	]

	METRIC_DISPLAY_NAMES = {
		"all_nc1_k2": "NC1: Variability Collapse",
		"all_nc2_angle_mean_dist": "NC2-Angle: Simplex ETF",
		"all_nc2_norm": "NC2-Norm: Simplex ETF",
		"all_gnc2": "GNC2: Hyperspherical Uniformity",
		"all_nc3": "NC3: Self-Duality",
		"all_nc4": "NC4: Classifier Agreement",
	}

	MODEL_DISPLAY_NAMES = {
		"bet": "BeT",
		"vqbet": "VQ-BeT",
		"openvla": "OpenVLA",
		"openpi": "π0-FAST",
	}

	DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
	OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "output")

	# Keep thresholds aligned with each original script.
	MODEL_SPECS = {
		"bet": {
			"npy_dir": os.path.join(DATA_DIR, f"bet_{LIBERO_TYPE}"),
			"labels_file": "count_unique_labels.npy",
			"success_threshold": 0.0,
		},
		"vqbet": {
			"npy_dir": os.path.join(DATA_DIR, f"vqbet_{LIBERO_TYPE}"),
			"labels_file": "count_unique_labels.npy",
			"success_threshold": 0.0,
		},
		"openvla": {
			"npy_dir": os.path.join(DATA_DIR, f"openvla_{LIBERO_TYPE}"),
			"labels_file": "count_unique_labels.npy",
			"success_threshold": 0.05,
		},
		"openpi": {
			"npy_dir": os.path.join(DATA_DIR, f"openpi_{LIBERO_TYPE}"),
			"labels_file": "unique_labels.npy",
			"success_threshold": 0.05,
		},
	}

	def get_shared_label_cmap_and_norm(global_labels):
		global_labels = np.array(sorted(np.unique(global_labels)), dtype=int)
		if len(global_labels) == 0:
			raise ValueError("No labels found for shared color scale.")

		if len(global_labels) == 1:
			palette = np.array([[43 / 255, 123 / 255, 186 / 255, 1.0]])
		else:
			base_cmap = plt.get_cmap("viridis")
			palette = base_cmap(np.linspace(0.35, 0.9, len(global_labels)))

		cmap = mcolors.ListedColormap(palette)
		boundaries = np.arange(len(global_labels) + 1) - 0.5
		norm = mcolors.BoundaryNorm(boundaries, cmap.N)
		label_to_index = {label: idx for idx, label in enumerate(global_labels)}

		return global_labels, cmap, norm, label_to_index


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
			"x_fit": x_fit,
			"y_fit": y_fit,
			"ci_low": y_fit - ci,
			"ci_high": y_fit + ci,
			"correlation": correlation,
			"n_points": len(x_sorted),
		}


	def load_processed_data(spec):
		npy_dir = spec["npy_dir"]
		plots = np.load(os.path.join(npy_dir, "plots_dict.npy"), allow_pickle=True).item()
		task_success = np.load(os.path.join(npy_dir, "task_success.npy"), allow_pickle=True)
		count_unique_labels = np.load(os.path.join(npy_dir, spec["labels_file"]), allow_pickle=True)

		valid_mask = task_success > spec["success_threshold"]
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


	def save_figure_all_formats(fig, output_stem):
		fig.savefig(f"{output_stem}.png", bbox_inches="tight")
		fig.savefig(f"{output_stem}.pdf", bbox_inches="tight")


	def main():
		os.makedirs(OUTPUT_DIR, exist_ok=True)

		model_names = list(MODEL_SPECS.keys())
		n_rows = len(model_names)
		n_cols = len(METRIC_NAMES)

		processed_by_model = {
			model_name: load_processed_data(MODEL_SPECS[model_name])
			for model_name in model_names
		}

		all_labels_global = []
		for processed_data in processed_by_model.values():
			for data in processed_data.values():
				all_labels_global.extend(data["labels_sorted"].tolist())

		global_labels, shared_cmap, shared_norm, label_to_index = get_shared_label_cmap_and_norm(all_labels_global)

		fig, axes = plt.subplots(
			n_rows,
			n_cols,
			figsize=(FIG_WIDTH * n_cols * 0.95, FIG_HEIGHT * n_rows * 0.9),
			dpi=300,
			constrained_layout=False,
		)

		if n_rows == 1:
			axes = np.array([axes])

		last_scatter = None

		for row_idx, model_name in enumerate(model_names):
			processed_data = processed_by_model[model_name]

			for col_idx, metric_name in enumerate(METRIC_NAMES):
				ax = axes[row_idx, col_idx]

				if metric_name not in processed_data:
					ax.set_visible(False)
					continue

				data = processed_data[metric_name]
				x_sorted = data["x_sorted"]
				y_sorted = data["y_sorted"]
				labels_sorted = data["labels_sorted"]

				color_indices = np.array([label_to_index[label] for label in labels_sorted])
				scatter = ax.scatter(
					x_sorted,
					y_sorted,
					c=color_indices,
					cmap=shared_cmap,
					norm=shared_norm,
					marker="o",
					s=20,
					alpha=0.9,
					edgecolors="white",
					linewidth=0.25,
					zorder=2,
				)

				fit_result = get_linear_fit_with_band(x_sorted, y_sorted)
				if fit_result is not None:
					ax.fill_between(
						fit_result["x_fit"],
						fit_result["ci_low"],
						fit_result["ci_high"],
						color=COLOR_FIT_BAND,
						alpha=0.35,
						linewidth=0,
						zorder=1,
					)
					ax.plot(
						fit_result["x_fit"],
						fit_result["y_fit"],
						color=COLOR_FIT,
						linewidth=1.4,
						zorder=3,
					)
					ax.text(
						0.04,
						0.96,
						f"r = {fit_result['correlation']:.2f}",
						transform=ax.transAxes,
						va="top",
						ha="left",
						fontsize=8,
						color="#30353b",
						bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.9),
					)

				if row_idx == 0:
					ax.set_title(METRIC_DISPLAY_NAMES[metric_name], pad=4)
				if col_idx == 0:
					ax.set_ylabel(MODEL_DISPLAY_NAMES.get(model_name, model_name))

				ax.spines["top"].set_visible(False)
				ax.spines["right"].set_visible(False)
				ax.grid(axis="y", color=COLOR_GRID, linewidth=0.4, alpha=0.7)
				ax.margins(x=0.03, y=0.08)

				last_scatter = scatter

		fig.supxlabel("Task success", x=0.48, y=0.055)
		fig.subplots_adjust(bottom=0.105, wspace=0.28, hspace=0.28)

		if last_scatter is not None:
			cbar = fig.colorbar(last_scatter, ax=axes.ravel().tolist(), pad=0.01, shrink=0.93)
			cbar.set_label("Count unique action tokens")
			if len(global_labels) <= 15:
				tick_positions = np.arange(len(global_labels))
				tick_labels = global_labels
			else:
				tick_idx = np.linspace(0, len(global_labels) - 1, 8, dtype=int)
				tick_idx = np.unique(tick_idx)
				tick_positions = tick_idx
				tick_labels = global_labels[tick_idx]

			cbar.set_ticks(tick_positions)
			cbar.set_ticklabels(tick_labels)
			cbar.outline.set_linewidth(0.4)

		output_stem = os.path.join(OUTPUT_DIR, f"combined_line_all_models_{LIBERO_TYPE}")
		save_figure_all_formats(fig, output_stem)
		plt.close(fig)
		print(f"Saved: {output_stem}.png and {output_stem}.pdf")


	if __name__ == "__main__":
		main()
