# NC-Regularized Diffusion Policy

This directory contains the diffusion-policy training release used for the LIBERO-GOAL and ManiSkill NC-regularization experiments.

## Setup

From this directory, install the package in an isolated Python environment:

```bash
pip install -e ".[test]"
# Add the LIBERO loader only when needed:
pip install -e ".[libero]"
```

## 1. Build fixed action groups

The auxiliary labels are obtained once by k-means over individual, unnormalized actions with 64 clusters, 200 iterations, and seed 0. The saved assignments and centroids remain fixed during policy training.

ManiSkill archive:

```bash
python -m nc_dp.action_groups \
  --input "$MANISKILL_DATA_ROOT/maniskill_push_cube.npy" \
  --output "$ACTION_GROUP_ROOT/push_cube_k64.npz"
```

LIBERO-GOAL first exports the selected deterministic training split and applies the released gripper convention:

```bash
python export_libero_actions.py \
  --dataset "$LIBERO_RLDS_ROOT" \
  --num-demos 100 \
  --output /tmp/libero_goal_100_actions.npy
python -m nc_dp.action_groups \
  --input /tmp/libero_goal_100_actions.npy \
  --output "$ACTION_GROUP_ROOT/libero_goal_100_k64.npz"
```

## 2. Train

```bash
export MANISKILL_DATA_ROOT=/path/to/maniskill_archives
export LIBERO_RLDS_ROOT=/path/to/libero_rlds
export ACTION_GROUP_ROOT=/path/to/action_groups

# ManiSkill (DINOv2; use --vision-encoder resnet18 for the ResNet comparison)
python train.py --config configs/maniskill/push_cube.yaml --seed 0

# LIBERO-GOAL; demo budgets can be overridden without duplicating configs
python train.py --config configs/libero_goal.yaml --num-demos 100 --seed 0
```

Set `--nc-weight 0` for the matched baseline. Reported multi-seed comparisons use seeds 0, 1, and 2.

## Released settings

| Setting | ManiSkill | LIBERO-GOAL |
|---|---:|---:|
| Initial total NC weight | 0.01 | 0.05 |
| Regularized representation | normalized DINOv2 CLS token | visual + normalized state + projected CLIP language condition |
| NC1 / GNC2 component weights | 1.0 / 1.0 | 1.0 / 1.0 |
| Observation / prediction / action horizons | 2 / 16 / 8 | 2 / 16 / 8 |
| Training epochs / batch size | 300 / 64 | 300 / 64 |

The NC weight is held constant through epoch 20 and then linearly decayed over a 300-epoch horizon. The main entry points are `train.py`, `nc_dp/action_groups.py`, and `nc_dp/nc_regularization.py`.

## Data layout

ManiSkill inputs are NumPy mapping archives containing `end_frames`, `all_actions`, `all_agent_pose`, and `all_images`. LIBERO inputs are deterministic, unshuffled RLDS/TFDS training splits. Dataset files are not redistributed here.

Run the unit tests with:

```bash
pytest
```
