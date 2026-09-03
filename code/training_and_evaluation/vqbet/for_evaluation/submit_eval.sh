#!/bin/bash

#SBATCH -c 1 # Number of cores (-c)

#SBATCH -t 1-20:00 # Runtime in D-HH:MM, minimum of 10 minutes

#SBATCH -p seas_gpu # Partition to submit to

#SBATCH --account=hankyang_lab

#SBATCH --mem=200000 # Memory pool for all cores (see also --mem-per-cpu)

#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:1

#SBATCH -o eval_libero_spatial_output_%j.out # File to which STDOUT will be written, %j inserts jobid

#SBATCH -e eval_libero_spatial_errors_%j.err # File to which STDERR will be written, %j inserts jobid
python eval.py \
  agent=baku \
  suite=libero \
  dataloader=libero \
  suite/task=libero_spatial \
  suite.hidden_dim=256 \
  bc_weight=/n/holylabs/LABS/hankyang_lab/Users/hqi/03_08_2026_vqbet/BAKU_spatial/baku/exp_local/2026.03.08_train/vqbet/183417_hidden_dim_256/snapshot/0.pt \
  saved_folder=checkpoint_0

python eval.py \
  agent=baku \
  suite=libero \
  dataloader=libero \
  suite/task=libero_spatial \
  suite.hidden_dim=256 \
  bc_weight=/n/holylabs/LABS/hankyang_lab/Users/hqi/03_08_2026_vqbet/BAKU_spatial/baku/exp_local/2026.03.08_train/vqbet/183417_hidden_dim_256/snapshot/20000.pt \
  saved_folder=checkpoint_20000

python eval.py \
  agent=baku \
  suite=libero \
  dataloader=libero \
  suite/task=libero_spatial \
  suite.hidden_dim=256 \
  bc_weight=/n/holylabs/LABS/hankyang_lab/Users/hqi/03_08_2026_vqbet/BAKU_spatial/baku/exp_local/2026.03.08_train/vqbet/183417_hidden_dim_256/snapshot/40000.pt \
  saved_folder=checkpoint_40000


python eval.py \
  agent=baku \
  suite=libero \
  dataloader=libero \
  suite/task=libero_spatial \
  suite.hidden_dim=256 \
  bc_weight=/n/holylabs/LABS/hankyang_lab/Users/hqi/03_08_2026_vqbet/BAKU_spatial/baku/exp_local/2026.03.08_train/vqbet/183417_hidden_dim_256/snapshot/60000.pt \
  saved_folder=checkpoint_60000

python eval.py \
  agent=baku \
  suite=libero \
  dataloader=libero \
  suite/task=libero_spatial \
  suite.hidden_dim=256 \
  bc_weight=/n/holylabs/LABS/hankyang_lab/Users/hqi/03_08_2026_vqbet/BAKU_spatial/baku/exp_local/2026.03.08_train/vqbet/183417_hidden_dim_256/snapshot/80000.pt \
  saved_folder=checkpoint_80000