
# NC-Regularized π₀-FAST

This repository provides the implementation of Neural Collapse (NC)-inspired regularization for π₀-FAST, accompanying our paper:

**Action-aligned Representation Geometry in Vision–Language–Action Models**

The implementation extends [OpenPI](https://github.com/Physical-Intelligence/openpi) with action-aligned geometric regularization while retaining the original model architecture, autoregressive action-prediction objective, and inference pipeline.

## Method

We introduce NC-inspired regularization to encourage structured action-predictive representations during policy learning:

$$
\mathcal{L} =
\mathcal{L}_{\mathrm{policy}} +
\lambda \left(
\mathcal{R}_{\mathrm{NC1}} +
\gamma \mathcal{R}_{\mathrm{GNC2}}
\right).
$$

- **NC1:** Encourages within-group compactness relative to between-group separation.
- **GNC2:** Encourages structured angular organization of action-group means.

The regularization terms are computed on final-layer transformer representations aligned with valid ground-truth FAST action tokens. Non-action tokens are excluded.

See the accompanying paper and Supplementary Note 4 for the mathematical formulation and experimental details.

## Installation

Requirements follow upstream OpenPI: Linux, Python 3.11, and an NVIDIA GPU for model training.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```bash
git clone <repository-url> openpi-nc
cd openpi-nc

GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
```

## Configuration

NC regularization is configured through `Pi0FASTConfig`.

| Parameter | Default | Description |
|---|---:|---|
| `nc_loss_weight` | `0.05` | Overall regularization weight λ |
| `nc_gnc2_weight` | `1.0` | Relative GNC2 weight γ |
| `nc_num_action_token_classes` | `1024` | FAST action-token vocabulary size |
| `nc_min_tokens` | `32` | Minimum valid tokens per batch |
| `nc_eps` | `1e-6` | Numerical stability constant |

The regularization weights evaluated in the paper are:

$$
\lambda \in \{0, 0.01, 0.02, 0.05, 0.1, 0.2\}.
$$

Setting `nc_loss_weight=0` recovers the original imitation-learning objective.

## Training

Prepare a LeRobot-format dataset and define a training configuration in `src/openpi/training/config.py` using `Pi0FASTConfig` and `TokenizeFASTInputs`.

Compute dataset normalization statistics:

```bash
uv run scripts/compute_norm_stats.py \
    --config-name <config-name>
```

Train with NC-inspired regularization:

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
uv run scripts/train.py <config-name> \
    --exp-name=nc-run \
    --model.nc-loss-weight=0.05 \
    --model.nc-gnc2-weight=1.0
```

Train the imitation-only baseline using the same configuration:

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
uv run scripts/train.py <config-name> \
    --exp-name=baseline \
    --model.nc-loss-weight=0
```

Training logs include the imitation loss, NC1, GNC2, regularization loss, total loss, and action-token statistics.

Checkpoints are saved to `checkpoints/<config-name>/<exp-name>` by default.

## Implementation

The main modifications are located in:

- `src/openpi/models/pi0_fast.py`: NC-inspired regularization.
- `src/openpi/models/tokenizer.py`: FAST action-token metadata.
- `src/openpi/transforms.py`: Action-token metadata processing.
- `src/openpi/models/model.py`: Observation metadata.
- `scripts/train.py`: Training and metric logging.

## Validation

Run the focused unit tests:

```bash
uv run pytest \
    src/openpi/models/pi0_fast_nc_test.py \
    src/openpi/models/tokenizer_test.py \
    src/openpi/transforms_test.py
```

These tests do not require pretrained model checkpoints.

## Attribution and License

This implementation is based on [OpenPI](https://github.com/Physical-Intelligence/openpi) by Physical Intelligence and is an independent research extension.

See [LICENSE](LICENSE) for the Apache License 2.0 and [LICENSE_GEMMA.txt](LICENSE_GEMMA.txt) for additional Gemma terms.

This release contains source code only. Datasets, model checkpoints, and experimental outputs are not included.

