#!/bin/bash

#SBATCH -c 1 # Number of cores (-c)

#SBATCH -t 1-20:00 # Runtime in D-HH:MM, minimum of 10 minutes

#SBATCH -p seas_gpu # Partition to submit to

#SBATCH --account=hankyang_lab

#SBATCH --mem=100000 # Memory pool for all cores (see also --mem-per-cpu)

#SBATCH --gres=gpu:1

#SBATCH -o train_libero_spatial_output_%j.out # File to which STDOUT will be written, %j inserts jobid

#SBATCH -e train_libero_spatial_errors_%j.err # File to which STDERR will be written, %j inserts jobid
python train.py agent=baku suite=libero dataloader=libero suite/task=libero_spatial suite.hidden_dim=256