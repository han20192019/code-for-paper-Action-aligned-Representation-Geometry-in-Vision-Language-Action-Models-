import h5py
import numpy as np
import os

#start calculating NC
import numpy as np
from collections import defaultdict
from nc_metrics import *

from glob import glob

import os, re
score_dict = {}
LOG_DIR = "/n/holylabs/LABS/hankyang_lab/Users/hqi/02_12_2026_openvla/openvla/experiments/logs/logs_object"

ckpt_re  = re.compile(r"Checkpoint:\s*(\d+)")
total_re = re.compile(r"Current total success rate:\s*([0-9]*\.?[0-9]+)")

for root, _, files in os.walk(LOG_DIR):
    for name in files:
        path = os.path.join(root, name)
        try:
            text = open(path, "r", errors="ignore").read()
        except Exception:
            continue

        ckpt = ckpt_re.search(text)
        totals = total_re.findall(text)

        if ckpt and totals:
            print(f"{path}\tcheckpoint={ckpt.group(1)}\tlast_total_success={totals[-1]}")

            score_dict[int(ckpt.group(1))] = totals[-1]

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

for checkpoint in [250, 750]+list(range(1250, 4000, 250))+list(range(4000, 20000, 1000))+[20000, 22000, 24000, 26000]:

    if checkpoint in score_dict.keys():
        true_epoch.append(checkpoint)
        arrays = []
        numbers = []
        task_success.append(score_dict[checkpoint])

        for task_id in range(10):
            for episode_id in range(10):
                path = f"/n/holylabs/LABS/hankyang_lab/Users/hqi/02_12_2026_openvla/libero_object_result/checkpoint_{checkpoint}_embedding/model_object_env_object_task{task_id}_episode{episode_id}.h5"
                with h5py.File(path, "r") as f:
                    arrays.append(f["embedding"][:])
                    numbers.append(f["logits"][:])

        arrays = np.concatenate(arrays, axis=0)
        numbers = np.concatenate(numbers, axis=0)
        print(arrays.shape)   # (N, 4096)
        print(numbers.shape)  # (N,)

        model_weight = np.load(f"/n/holylabs/LABS/hankyang_lab/Users/hqi/02_12_2026_openvla/libero_object_result/model_weight/checkpoint_{checkpoint}_model_weight.npy")
        model_weight = model_weight[31744:32000,:]
        
        labels = numbers.astype(np.int32) - 31744 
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

output_dir = "./figures"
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