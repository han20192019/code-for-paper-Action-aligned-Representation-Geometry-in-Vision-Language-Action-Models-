#!/bin/bash

#SBATCH -c 1 # Number of cores (-c)

#SBATCH -t 1-20:00 # Runtime in D-HH:MM, minimum of 10 minutes

#SBATCH -p seas_gpu # Partition to submit to

#SBATCH --account=hankyang_lab

#SBATCH --mem=200000 # Memory pool for all cores (see also --mem-per-cpu)

#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:1

#SBATCH -o eval_libero_output_%j.out # File to which STDOUT will be written, %j inserts jobid

#SBATCH -e eval_libero_errors_%j.err # File to which STDERR will be written, %j inserts jobid

set -euo pipefail

# How to use:
# 1) Select a split by editing TASK below.
#    Valid options: libero_goal, libero_10, libero_object, libero_spatial
# 2) Select checkpoint step by editing CHECKPOINT_STEP (e.g., 600000).
# 3) Submit with: sbatch submit_eval.sh
# Example:
#    TASK="libero_goal"
#    CHECKPOINT_STEP="600000"

TASK="libero_goal"
CHECKPOINT_STEP="600000"

case "$TASK" in
  libero_goal|libero_10|libero_object|libero_spatial)
    ;;
  *)
    echo "Invalid TASK: $TASK"
    echo "Set TASK to one of: libero_goal, libero_10, libero_object, libero_spatial"
    exit 1
    ;;
esac

if [[ ! "$CHECKPOINT_STEP" =~ ^[0-9]+$ ]]; then
  echo "Invalid CHECKPOINT_STEP: $CHECKPOINT_STEP"
  echo "Set CHECKPOINT_STEP to digits only, e.g. 600000"
  exit 1
fi


python eval.py \
  agent=baku \
  suite=libero \
  dataloader=libero \
  suite/task="$TASK" \
  suite.hidden_dim=256 \
  bc_weight=exp_local/TODO:fill in the checkpoint path/"${CHECKPOINT_STEP}".pt \
  saved_folder=checkpoint_"${CHECKPOINT_STEP}"