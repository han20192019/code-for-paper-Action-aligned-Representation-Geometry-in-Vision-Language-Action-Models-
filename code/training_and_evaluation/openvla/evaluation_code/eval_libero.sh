#examples for evaluating on libero object task

#!/bin/bash

#SBATCH -c 1 # Number of cores (-c)

#SBATCH -t 1-20:00 # Runtime in D-HH:MM, minimum of 10 minutes

#SBATCH -p gpu # Partition to submit to

#SBATCH --account=hankyang_lab

#SBATCH --mem=200000 # Memory pool for all cores (see also --mem-per-cpu)

#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:1

#SBATCH -o eval_openvla_object_output_%j.out # File to which STDOUT will be written, %j inserts jobid

#SBATCH -e eval_openvla_object_errors_%j.err # File to which STDERR will be written, %j inserts jobid

export folder_name="libero_object_result"
export here_task_name="model_object_env_object"

pretrained_checkpoint="${PRETRAINED_CHECKPOINT:-/n/holylabs/LABS/hankyang_lab/Users/hqi/02_12_2026_openvla/openvla/runs_smaller_interval/openvla-7b+libero_object_no_noops+b64+lr-0.0005+lora-r32+dropout-0.0--image_aug--no_chkpt}"

python experiments/robot/libero/run_libero_eval.py \
  --model_family openvla \
  --pretrained_checkpoint "$pretrained_checkpoint" \
  --task_suite_name libero_object \
  --center_crop True
