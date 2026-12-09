# Code for *Action-Aligned Representation Geometry in Vision-Language-Action Models*

Official code release for the paper *Action-Aligned Representation Geometry in Vision-Language-Action Models*.

## Repository structure

| Directory | Contents |
|---|---|
| `code/training_and_evaluation/openpi/` | OpenPI training, evaluation, and representation analysis |
| `code/training_and_evaluation/openvla/` | OpenVLA training, evaluation, and representation analysis |
| `code/training_and_evaluation/baku/` | BAKU training, evaluation, and representation analysis |
| `code/training_and_evaluation/vqbet/` | VQ-BeT training, evaluation, and representation analysis |
| `code/training_and_evaluation/diffusion_policy_nc/` | NC-regularized diffusion policy for LIBERO-GOAL and ManiSkill |
| `code/figures/` | Figure and analysis scripts |
| `data/figures/` | Processed source data |

Each policy family retains its own dependencies and upstream project structure. Model-specific instructions are provided within the corresponding directory.

## Quick check

The top-level dispatcher lists the available model workflows and validates the release structure without downloading datasets or checkpoints:

```bash
python run.py list
python run.py check
```

The capsule entry point `code/run` provides the same check.

## Data

The modified LIBERO RLDS dataset is available from [Hugging Face](https://huggingface.co/datasets/openvla/modified_libero_rlds). Raw datasets and model checkpoints are not duplicated in this repository.

## Computational resources

The full training experiments used two NVIDIA A100 SXM4 GPUs (80 GB each), 16 CPU cores, and 200 GB of system memory.

