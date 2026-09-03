import h5py
import numpy as np
import os

#start calculating NC
import numpy as np
from collections import defaultdict
from nc_metrics import *
import pandas as pd
from glob import glob

import os, re
score_dict = {}

for checkpoint in list(range(0, 40000, 2000))+list(range(40000, 600001, 20000)):
    base_dir = "logs"
    filename = "eval.csv"
    
    paths_csv = glob(os.path.join(f"/n/holylabs/LABS/hankyang_lab/Users/hqi/03_08_2026_vqbet/BAKU_spatial/baku/exp_local/eval/2026.03.12_eval/checkpoint_{checkpoint}", "*", "eval.csv"))

    df = pd.read_csv(paths_csv[0])
    reward_here = df.loc[0, "episode_reward"]
    score_dict[checkpoint] = reward_here


all_nc1_k0 = []
all_nc1_k2 = []
all_gnc2 = []
all_nc2_norm = []
all_nc2_angle = []
all_nc2_angle_mean_dist = []
all_nc2_angle_median_dist = []
all_unc3 = []
all_nc3 = []
all_nc4 = []
task_success = []

true_epoch = []
count_unique_labels = []

for checkpoint in list(range(2000, 40000, 2000))+list(range(40000, 600001, 20000)):
    print(f"Processing checkpoint {checkpoint}...")
    if checkpoint in score_dict.keys():
        true_epoch.append(checkpoint)
        arrays = []
        numbers = []
        task_success.append(score_dict[checkpoint])

        for task_id in range(10):
            for episode_id in range(10):
                path = f"/n/holylabs/LABS/hankyang_lab/Users/hqi/03_08_2026_vqbet/BAKU_spatial/vqbet_saved_feature_model_{checkpoint}/env_libero_spatial_feature_env{task_id}_episode{episode_id}.h5"
                with h5py.File(path, "r") as f:
                    arrays.append(f["embedding_first"][:])
                    numbers.append(f["multinomial_logits_first"][:])

        arrays = np.concatenate(arrays, axis=0)
        numbers = np.concatenate(numbers, axis=0)
        print(arrays.shape)   # (N, 4096)
        print(numbers.shape)  # (N,)

        model_weight = np.load(f"/n/holylabs/LABS/hankyang_lab/Users/hqi/03_08_2026_vqbet/BAKU_spatial/model_weight/model_{checkpoint}_vqbet_weight_1.npy")
        
        labels = numbers.astype(np.int32) 
        unique_labels, counts = np.unique(labels, return_counts=True)
        print("Number of unique labels:", len(unique_labels))
        count_unique_labels.append(len(unique_labels))

        new_labels = labels
        all_feature = arrays
        label_lists = list(new_labels)

        nc1_k0, nc1_k0_log = compute_nc1_cdnv(all_feature, label_lists, k=0)
        nc1_k2, nc1_k2_log = compute_nc1_cdnv(all_feature, label_lists, k=2)
        gnc2 = compute_g_nc2(all_feature, label_lists)
        nc2_norm, nc2_angle, mean_angle_dist, median_angle_dist = compute_nc2_equinormness_and_equiangularity(all_feature, label_lists)
        unc3 = compute_u_nc3(all_feature, label_lists, model_weight)
        nc3 = compute_nc3(all_feature, label_lists, model_weight)
        nc4 = compute_nc4(all_feature, label_lists, model_weight)

        print("nc1_k0 = ", nc1_k0)
        print("nc1_k2 = ", nc1_k2)
        print("gnc2 = ", gnc2)
        print("nc2_norm = ", nc2_norm)
        print("nc2_angle = ", nc2_angle)
        print("nc2_angle_mean_dist = ", mean_angle_dist)
        print("nc2_angle_median_dist = ", median_angle_dist)
        print("unc3 = ", unc3)
        print("nc3 = ", nc3)
        print('nc4 = ', nc4)

        all_nc1_k0.append(nc1_k0)
        all_nc1_k2.append(nc1_k2)
        all_gnc2.append(gnc2)
        all_nc2_norm.append(nc2_norm)
        all_nc2_angle.append(nc2_angle)
        all_nc2_angle_mean_dist.append(mean_angle_dist)
        all_nc2_angle_median_dist.append(median_angle_dist)
        all_unc3.append(unc3)
        all_nc3.append(nc3)
        all_nc4.append(nc4)


import matplotlib.pyplot as plt

output_dir = "./figures_multinomial_1"
npy_dir = os.path.join(output_dir, "npy")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(npy_dir, exist_ok=True)

plots = {
    "all_nc1_k0": all_nc1_k0,
    "all_nc1_k2": all_nc1_k2,
    "all_gnc2": all_gnc2,
    "all_nc2_norm": all_nc2_norm,
    "all_nc2_angle": all_nc2_angle,
    "all_nc2_angle_mean_dist": all_nc2_angle_mean_dist,
    "all_nc2_angle_median_dist": all_nc2_angle_median_dist,
    "all_unc3": all_unc3,
    "all_nc3": all_nc3,
    "all_nc4": all_nc4,
}

task_success = np.array(task_success, dtype=float)



# Persist filtered metrics so figures can be regenerated without recomputing NC metrics.
plots_to_save = {
    k: np.array(v, dtype=float)
    for k, v in plots.items()
}
np.save(os.path.join(npy_dir, "plots_dict.npy"), plots_to_save, allow_pickle=True)
np.save(os.path.join(npy_dir, "task_success.npy"), task_success)
np.save(os.path.join(npy_dir, "count_unique_labels.npy"), np.array(count_unique_labels, dtype=int))
np.save(os.path.join(npy_dir, "true_epoch.npy"), np.array(true_epoch, dtype=int))

for name, y in plots.items():
    y_array = np.array(y, dtype=float)

    # sort by x-axis
    sorted_indices = np.argsort(task_success)
    x_sorted = task_success[sorted_indices]
    y_sorted = y_array[sorted_indices]

    plt.figure()
    plt.scatter(x_sorted, y_sorted, marker='o')
    plt.xlabel("task_success")
    plt.ylabel(name)

    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.savefig(f"{output_dir}/{name}.png", bbox_inches="tight")
    plt.close()