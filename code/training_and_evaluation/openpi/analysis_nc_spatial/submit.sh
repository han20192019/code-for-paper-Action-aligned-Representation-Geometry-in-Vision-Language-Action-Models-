#!/bin/bash

#SBATCH -c 1 # Number of cores (-c)

#SBATCH -t 1-20:00 # Runtime in D-HH:MM, minimum of 10 minutes

#SBATCH -p seas_gpu,gpu # Partition to submit to

#SBATCH --account=hankyang_lab

#SBATCH --mem=200000 # Memory pool for all cores (see also --mem-per-cpu)

#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:1

#SBATCH -o nc_metric_output_%j.out # File to which STDOUT will be written, %j inserts jobid

#SBATCH -e nc_metric_errors_%j.err # File to which STDERR will be written, %j inserts jobid

python script_formal.py