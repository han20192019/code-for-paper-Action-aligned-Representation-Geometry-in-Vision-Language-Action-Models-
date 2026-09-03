#examples for finetuning on libero 10 task

#!/bin/bash
#SBATCH -J openvla_libero_2gpu
#SBATCH -p gpu
#SBATCH --account=hankyang_lab
#SBATCH -t 2-20:00
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH -o trainnew_openvla_10_output_%j.out
#SBATCH -e trainnew_openvla_10_errors_%j.err

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0,1

srun torchrun \
  --standalone \
  --nnodes 1 \
  --nproc-per-node 2 \
  vla-scripts/finetune.py \
  --vla_path /n/holylabs/LABS/hankyang_lab/Users/hqi/02_12_2026_openvla/openvla/runs_smaller_interval_set2/openvla-7b+libero_10_no_noops+b64+lr-0.0005+lora-r32+dropout-0.0--image_aug--20000_chkpt \
  --data_root_dir /n/holylabs/LABS/hankyang_lab/Users/hqi/02_12_2026_openvla/libero_data/modified_libero_rlds \
  --dataset_name libero_10_no_noops \
  --use_lora True \
  --use_quantization False \
  --lora_rank 32 \
  --lora_dropout 0.0 \
  --batch_size 8 \
  --grad_accumulation_steps 8 \
  --learning_rate 5e-4 \
  --shuffle_buffer_size 100000 \
  --image_aug True \
  --save_steps 5000 \
  --max_steps 30000 \
  --wandb_entity hqi2019-harvard-university