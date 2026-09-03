#!/bin/bash

#SBATCH -c 1 # Number of cores (-c)

#SBATCH -t 1-20:00 # Runtime in D-HH:MM, minimum of 10 minutes

#SBATCH -p seas_gpu # Partition to submit to

#SBATCH --account=hankyang_lab

#SBATCH --mem=200000 # Memory pool for all cores (see also --mem-per-cpu)

#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:1

#SBATCH -o train_pi0_fast_spatial_output_%j.out # File to which STDOUT will be written, %j inserts jobid

#SBATCH -e train_pi0_fast_spatial_errors_%j.err # File to which STDERR will be written, %j inserts jobid

export OPENPI_DATA_HOME=/n/holylabs/LABS/hankyang_lab/Users/hqi/02_14_2026_openpi_new/openpi_cache
export UV_CACHE_DIR=/n/holylabs/LABS/hankyang_lab/Users/hqi/02_14_2026_openpi_new/uv_cache
export HF_LEROBOT_HOME=/n/holylabs/LABS/hankyang_lab/Users/hqi/hf_lerobot_home
export HF_HOME=/n/holylabs/LABS/hankyang_lab/Users/hqi/02_14_2026_openpi_new/hf_home
export HF_DATASETS_CACHE=/n/holylabs/LABS/hankyang_lab/Users/hqi/02_14_2026_openpi_new/hf_datasets

export CUDA_VISIBLE_DEVICES=0
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi0_fast_libero_spatial_low_mem_finetune   --exp-name=my_experiment 
