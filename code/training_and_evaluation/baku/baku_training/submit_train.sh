#!/bin/bash

#SBATCH -c 1 # Number of cores (-c)

#SBATCH -t 1-20:00 # Runtime in D-HH:MM, minimum of 10 minutes

#SBATCH -p seas_gpu # Partition to submit to

#SBATCH --account=hankyang_lab

#SBATCH --mem=100000 # Memory pool for all cores (see also --mem-per-cpu)

#SBATCH --gres=gpu:1

#SBATCH -o train_libero_output_%j.out # File to which STDOUT will be written, %j inserts jobid

#SBATCH -e train_libero_errors_%j.err # File to which STDERR will be written, %j inserts jobid

set -euo pipefail

# How to use:
# 1) Select a split by editing TASK below.
#    Valid options: libero_goal, libero_10, libero_object, libero_spatial
# 2) Submit with: sbatch submit_train.sh
# Example:
#    TASK="libero_goal"

TASK="libero_10"

case "$TASK" in
	libero_goal|libero_10|libero_object|libero_spatial)
		;;
	*)
		echo "Invalid TASK: $TASK"
		echo "Set TASK to one of: libero_goal, libero_10, libero_object, libero_spatial"
		exit 1
		;;
esac

echo "Starting BAKU training for task: $TASK"
python train.py agent=baku suite=libero dataloader=libero suite/task="$TASK" suite.hidden_dim=256