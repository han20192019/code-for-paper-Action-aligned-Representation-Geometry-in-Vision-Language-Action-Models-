# Code for *Action-Aligned Representation Geometry in Vision-Language-Action Models*

This repository contains the primary training, evaluation, and analysis code for our paper, *Action-Aligned Representation Geometry in Vision-Language-Action Models*.

## Repository Structure

- `code/training_and_evaluation/` contains scripts for training, evaluating, and performing NC analysis on four representative vision-language-action (VLA) models.
- `data/figures/` contains the processed data and scripts required to reproduce the main figures in the paper. Before running a script, please place the required data files in the corresponding script directory.

## Dataset

The raw LIBERO dataset can be downloaded from [Hugging Face](https://huggingface.co/datasets/openvla/modified_libero_rlds).

## Computational Resources

For training, we used:

- Two NVIDIA A100 SXM4 GPUs with 80 GB of memory each
- 16 CPU cores
- 200 GB of system memory

Training may require substantial computational resources. To facilitate reproduction without retraining the models, we provide the processed data required to generate each figure in the `data/figures/` directory.

