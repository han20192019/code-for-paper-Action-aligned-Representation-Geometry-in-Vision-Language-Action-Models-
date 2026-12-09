# Code for *Action-Aligned Representation Geometry in Vision-Language-Action Models*

Official code release for the paper *Action-Aligned Representation Geometry in Vision-Language-Action Models*. This repository contains the training, evaluation, representation-analysis, and processed-data workflows used to study action-aligned geometry across several robot-policy families.

## What is included

- Training and evaluation workflows for OpenPI, OpenVLA, BAKU, VQ-BeT, and diffusion policies.
- Neural-collapse and action-alignment analysis code for intermediate or final policy representations.
- A source-only OpenPI fork implementing NC regularization for π₀-FAST action-token representations.
- A self-contained NC-regularized diffusion-policy release for LIBERO-GOAL and ManiSkill.
- Processed source data and plotting scripts for reproducing the paper's analyses without retraining every policy.
- A lightweight top-level dispatcher that exposes the available workflows and checks the release layout.

## Repository structure

| Policy or component | Training | Evaluation and analysis |
|---|---|---|
| OpenPI | `code/training_and_evaluation/openpi/nc_regularization/` | `for_evaluation/`, `analysis_nc_spatial/`; original task scripts remain in `for_training/` |
| OpenVLA | `code/training_and_evaluation/openvla/training_code/` | `evaluation_code/`, `analysis_nc/` |
| BAKU | `code/training_and_evaluation/baku/baku_training/` | `baku_evaluation_finallayer/`, `baku_evaluation_middlelayer/`, `analysis_nc/` |
| VQ-BeT | `code/training_and_evaluation/vqbet/for_training/` | `for_evaluation/`, `analysis_nc/` |
| Diffusion policy | `code/training_and_evaluation/diffusion_policy_nc/train.py` | Shared NC loss, action grouping, configurations, and tests are included in the same directory |
| Figure workflows | — | `code/figures/` with corresponding processed data under `data/figures/` |

The RoboCasa analysis is organized under `code/figures/robocasa/` and `data/figures/robocasa/`.

## Quick start

The repository-level dispatcher provides a dependency-light overview before any model environment is installed:

```bash
python run.py list
python run.py check
python run.py --help
```

`list` prints the policy-family workflow map. `check` verifies that the expected training directories, both NC implementations, focused OpenPI tests, and released configurations are present. Running `code/run` without arguments performs the same lightweight check for capsule-style execution.

After installing the corresponding model environment, the dispatcher exposes focused tests and training entry points for both NC releases:

```bash
python run.py test-openpi
python run.py train-openpi -- --help
python run.py test-diffusion
python run.py train-diffusion -- --help
```

## Reproducing experiments

1. **Select a policy family.** Use `python run.py list` and enter the corresponding directory in `code/training_and_evaluation/`.
2. **Create its environment.** The policy families are based on different upstream stacks, so their dependencies are intentionally kept separate rather than forced into one global environment.
3. **Prepare the dataset.** Set the dataset and checkpoint paths expected by the selected training or evaluation script. Dataset files and large pretrained checkpoints are not stored in Git.
4. **Run training or evaluation.** The released shell scripts and Python entry points retain the experiment-specific configurations used for each model family.
5. **Run representation analysis.** The `analysis_nc*` directories contain the feature-processing and geometry-analysis workflows.
6. **Regenerate plots when needed.** Plotting scripts are under `code/figures/`; their processed inputs are mirrored under `data/figures/`.

This organization supports two reproduction levels: full model retraining from the policy directories, or lightweight verification of analyses and plots from the released processed data.

## NC-regularized OpenPI

`code/training_and_evaluation/openpi/nc_regularization/` is a complete source-only OpenPI fork for NC-regularized π₀-FAST fine-tuning. 

- The FAST tokenizer returns ground-truth action-token class IDs and an aligned action-token mask during training.
- Data transforms carry this metadata into the OpenPI observation structure.
- NC1 and generalized-NC2 are computed on final hidden states associated with valid ground-truth action tokens.
- The training loop logs imitation loss, NC1, GNC2, valid-token count, represented-class count, NC loss, and total loss.
- Setting `nc_loss_weight=0` recovers the matched imitation-only objective.

The fork retains OpenPI's package structure, lightweight client, training and serving scripts, examples, documentation, lock file, and upstream licenses. Its main NC implementation and focused test are:

- `src/openpi/models/pi0_fast.py`
- `src/openpi/models/pi0_fast_nc_test.py`
- `src/openpi/models/tokenizer.py`
- `src/openpi/transforms.py`

From the NC release directory, install the locked environment and run the focused validation with:

```bash
cd code/training_and_evaluation/openpi/nc_regularization
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
uv run pytest src/openpi/models/pi0_fast_nc_test.py \
  src/openpi/models/tokenizer_test.py \
  src/openpi/transforms_test.py
```

The local OpenPI README documents the NC objective, configuration fields, normalization step, training command, baseline command, and upstream attribution. 

## NC-regularized diffusion policy

`code/training_and_evaluation/diffusion_policy_nc/` includes:

- The differentiable NC1 and generalized-NC2 objectives.
- Deterministic offline action grouping and fixed action-centroid assignments.
- ManiSkill NumPy and LIBERO RLDS dataset adapters.
- DINOv2 and ResNet-18 visual encoders and a conditional 1D diffusion U-Net.
- Command-line overrides for seeds, demonstration budgets, regularization weights, encoders, and data paths.
- Unit tests for action grouping, NC regularization, and temporal output shapes.

Its local `README.md` gives the installation, preprocessing, baseline, and training commands. Setting the NC coefficient to zero produces the matched diffusion-policy baseline.


The repository distinguishes between:

- **Raw data and checkpoints:** downloaded separately because of their size and original distribution terms.
- **Processed analysis data:** stored under `data/figures/` to support inspection and plot regeneration without full retraining.

No private absolute dataset paths or experiment-tracking accounts are required by the consolidated diffusion-policy workflow.

## Computational resources

The full training experiments used two NVIDIA A100 SXM4 GPUs (80 GB each), 16 CPU cores, and 200 GB of system memory. Lightweight release checks, unit tests, and processed-data plotting do not require the full training hardware.
