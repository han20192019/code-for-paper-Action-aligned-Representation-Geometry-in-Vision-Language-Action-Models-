#!/bin/bash

#SBATCH -c 1 # Number of cores (-c)

#SBATCH -t 1-20:00 # Runtime in D-HH:MM, minimum of 10 minutes

#SBATCH -p seas_gpu,gpu # Partition to submit to

#SBATCH --account=hankyang_lab

#SBATCH --mem=200000 # Memory pool for all cores (see also --mem-per-cpu)

#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:1

#SBATCH -o eval_libero_output_%j.out # File to which STDOUT will be written, %j inserts jobid

#SBATCH -e eval_libero_errors_%j.err # File to which STDERR will be written, %j inserts jobid

set -euo pipefail

# How to use:
# 1) Select TASK below.
#    Valid options: libero_goal, libero_10, libero_object, libero_spatial
# 2) Set SNAPSHOT_DIR to your checkpoint directory.
# 3) Set CHECKPOINT_STEPS to one or more checkpoint numbers (e.g., 600000 602000).
# 4) Submit with: sbatch submit_eval_middle_layer.sh

TASK="libero_goal"
SNAPSHOT_DIR="exp_local/TODO_fill_in_checkpoint_path"
CHECKPOINT_STEPS=(600000)

case "$TASK" in
  libero_goal|libero_10|libero_object|libero_spatial)
    ;;
  *)
    echo "Invalid TASK: $TASK"
    echo "Set TASK to one of: libero_goal, libero_10, libero_object, libero_spatial"
    exit 1
    ;;
esac

if [[ ! -d "$SNAPSHOT_DIR" ]]; then
  echo "Invalid SNAPSHOT_DIR: $SNAPSHOT_DIR"
  echo "Set SNAPSHOT_DIR to an existing checkpoint directory"
  exit 1
fi

for checkpoint in "${CHECKPOINT_STEPS[@]}"; do
  if [[ ! "$checkpoint" =~ ^[0-9]+$ ]]; then
    echo "Invalid checkpoint value: $checkpoint"
    echo "Each checkpoint must be digits only, e.g. 600000"
    exit 1
  fi

  echo "Running eval for task=$TASK checkpoint=$checkpoint"
  python eval.py \
    agent=baku \
    suite=libero \
    dataloader=libero \
    suite/task="$TASK" \
    suite.hidden_dim=256 \
    bc_weight="${SNAPSHOT_DIR}/${checkpoint}.pt" \
    saved_folder="checkpoint_${checkpoint}"
done