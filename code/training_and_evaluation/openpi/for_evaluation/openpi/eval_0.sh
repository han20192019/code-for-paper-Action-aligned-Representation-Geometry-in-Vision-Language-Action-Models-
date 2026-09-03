#!/bin/bash
#SBATCH --account=hankyang_lab
#SBATCH -p seas_gpu,gpu # Partition to submit to
#SBATCH -t 1-20:00 # Runtime in D-HH:MM, minimum of 10 minutes
#SBATCH -c 1 # Number of cores (-c)
#SBATCH --job-name=libero_eval
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:1
#SBATCH --mem=200000 # Memory pool for all cores (see also --mem-per-cpu)
#SBATCH --output=eval_libero_%j.out
#SBATCH --error=eval_libero_%j.err


echo "Running on node: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

# --- Go to repo root ---
cd /n/holylabs/hankyang_lab/Users/hqi/02_14_2026_openpi_new/openpi

# --- Activate your main openpi env (NOT examples/libero/.venv) ---

source examples/libero/.venv/bin/activate
# --- Fix MIG UUID issue (robosuite expects integer index) ---
export CUDA_VISIBLE_DEVICES=0

# --- Headless rendering ---
export MUJOCO_GL=egl

# --- Required for LIBERO ---
export PYTHONPATH=$PYTHONPATH:$PWD/third_party/libero

# Optional: move HF cache to scratch
export OPENPI_DATA_HOME=/n/holylabs/LABS/hankyang_lab/Users/hqi/02_14_2026_openpi_new/openpi_cache
export UV_CACHE_DIR=/n/holylabs/LABS/hankyang_lab/Users/hqi/02_14_2026_openpi_new/uv_cache
export HF_LEROBOT_HOME=/n/holylabs/LABS/hankyang_lab/Users/hqi/hf_lerobot_home
export HF_HOME=/n/holylabs/LABS/hankyang_lab/Users/hqi/02_14_2026_openpi_new/hf_home
export HF_DATASETS_CACHE=/n/holylabs/LABS/hankyang_lab/Users/hqi/02_14_2026_openpi_new/hf_datasets

CHECKPOINT="${1:-${current_CHECKPOINT:-0}}"
export current_CHECKPOINT="$CHECKPOINT"
export my_LIBERO_TYPE="libero_spatial"
export my_LIBERO_TYPE_SHORT="spatial"
PORT="${my_PORT:-8000}"
export my_PORT="$PORT"

#this is where to save the embedding
export OPENPI_CHECKPOINT=/n/netscratch/hankyang_lab/Lab/hanqi/pi0_fast_libero_saving_embedding/save_embedding_${my_LIBERO_TYPE}/${my_LIBERO_TYPE}_model_${current_CHECKPOINT}
export my_CONFIG=pi0_fast_${my_LIBERO_TYPE}_low_mem_finetune

#this is where to load the checkpoint
export my_DIR=/n/netscratch/hankyang_lab/Lab/hanqi/pi0_fast_checkpoints/pi0_fast_${my_LIBERO_TYPE}_low_mem_finetune/my_experiment/${current_CHECKPOINT}


echo "Starting LIBERO simulation (policy server is managed by main.py)..."
python examples/libero/main.py --args.port $my_PORT --args.task_suite_name $my_LIBERO_TYPE

echo "Done."
