# NC-Regularized π₀-FAST

This repository is a source-only release of an experimental Neural Collapse (NC) regularizer for the autoregressive π₀-FAST policy. It preserves the upstream OpenPI package, training stack, lightweight client, tests, documentation, and examples while adding action-token metadata and an NC objective to π₀-FAST fine-tuning.

## Upstream attribution

The implementation is derived from [Physical Intelligence's OpenPI project](https://github.com/Physical-Intelligence/openpi). OpenPI provides the π₀, π₀-FAST, and π₀.₅ model implementations, FAST tokenizer integration, data transforms, policy serving, and training infrastructure used here.

OpenPI source is distributed under the Apache License 2.0; see [LICENSE](LICENSE). Gemma components are subject to the additional terms in [LICENSE_GEMMA.txt](LICENSE_GEMMA.txt). This experimental NC extension is not an official Physical Intelligence release or endorsement.

## What changed

The NC path is intentionally narrow:

- `FASTTokenizer.tokenize()` can return FAST action-token class IDs and a position mask aligned with the complete PaliGemma token sequence.
- `TokenizeFASTInputs` carries that metadata into each training observation.
- `Observation` stores `action_token_ids` and `action_token_mask` without changing inference inputs.
- `Pi0FAST.compute_loss_with_metrics()` applies NC regularization to final hidden states aligned with valid ground-truth action tokens.
- The JAX training loop logs imitation loss, NC1, GNC2, valid-token count, represented-class count, NC loss, and total loss.
- Canonical `gemma_fast.py` and websocket-serving modules contain no activation-recording callbacks or experiment output hooks.

The regularizer is only active when the batch contains at least `nc_min_tokens` valid action tokens and more than one represented action-token class. Setting `nc_loss_weight=0` recovers the imitation-only objective.

## Installation

Requirements are the same as upstream OpenPI: Linux, Python 3.11, and an NVIDIA GPU for normal model training. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```bash
git clone <repository-url> openpi-nc
cd openpi-nc
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
```

The checked-in lock file uses only public registries, public Git repositories, and local workspace packages. No checkpoints or datasets are included.

## NC objective

For valid action-token hidden states $h_i$ with FAST class labels $y_i$, let $\mu_c$ be the mean hidden state for class $c$, let $\mu$ be the mean across valid tokens, and let $C$ be the set of classes represented in the batch.

The within-class and between-class scatters are

$$
S_W = \frac{1}{N}\sum_i \lVert h_i - \mu_{y_i}\rVert_2^2,
\qquad
S_B = \frac{1}{|C|}\sum_{c\in C}\lVert \mu_c - \mu\rVert_2^2.
$$

The NC1 term is

$$
L_{\mathrm{NC1}} = \frac{S_W}{S_B + \varepsilon}.
$$

For GNC2, centered class means are normalized as

$$
z_c = \frac{\mu_c-\mu}{\lVert\mu_c-\mu\rVert_2+\varepsilon}.
$$

For each ordered pair $c\ne c'$, the implementation computes

$$
q_{cc'} = -\log\left(\sqrt{\max(2-2z_c^\top z_{c'},\varepsilon)}+\varepsilon\right),
$$

and penalizes variation across pair geometry:

$$
L_{\mathrm{GNC2}} = \frac{\operatorname{std}(q)}{|\operatorname{mean}(q)|+\varepsilon}.
$$

The batch objective added to each example's autoregressive imitation loss is

$$
L = L_{\mathrm{imitation}} + \lambda_{\mathrm{NC}}
\left(L_{\mathrm{NC1}} + \lambda_{\mathrm{GNC2}}L_{\mathrm{GNC2}}\right).
$$

Only action-token classes in `[0, nc_num_action_token_classes)` participate. Prompt, state, padding, action delimiters, and out-of-range token IDs are excluded.

## Configuration

NC settings are fields on `Pi0FASTConfig`:

| Field | Default | Meaning |
| --- | ---: | --- |
| `nc_loss_weight` | `0.05` | $\lambda_{\mathrm{NC}}$, the outer NC weight |
| `nc_gnc2_weight` | `1.0` | $\lambda_{\mathrm{GNC2}}$, the relative GNC2 weight |
| `nc_num_action_token_classes` | `1024` | Number of valid FAST action-token classes |
| `nc_min_tokens` | `32` | Minimum valid action-token count required in a batch |
| `nc_eps` | `1e-6` | Numerical-stability constant |

For a custom config:

```python
from openpi.models import pi0_fast

model = pi0_fast.Pi0FASTConfig(
    action_dim=8,
    action_horizon=10,
    max_token_len=180,
    paligemma_variant="gemma_2b_lora",
    nc_loss_weight=0.05,
    nc_gnc2_weight=1.0,
    nc_num_action_token_classes=1024,
    nc_min_tokens=32,
)
```

The token-class count must cover the action-token vocabulary emitted by the selected FAST processor. A value that is too small silently excludes larger class IDs from NC statistics.

## Generic training workflow

1. Convert a robot dataset to LeRobot format using one of the source examples or an equivalent converter.
2. Add a `DataConfigFactory` and `TrainConfig` in `src/openpi/training/config.py`. Use `Pi0FASTConfig` and ensure `TokenizeFASTInputs` is present in the model transforms.
3. Compute normalization statistics:

   ```bash
   uv run scripts/compute_norm_stats.py --config-name <config-name>
   ```

4. Start training:

   ```bash
   XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py <config-name> \
     --exp-name=nc-run \
     --overwrite \
     --model.nc-loss-weight=0.05 \
     --model.nc-gnc2-weight=1.0 \
     --model.nc-num-action-token-classes=1024 \
     --model.nc-min-tokens=32
   ```

5. Compare against an imitation-only baseline by repeating the run with `--model.nc-loss-weight=0`.

Checkpoints default to `checkpoints/<config-name>/<exp-name>`. Dataset locations, output directories, and credentials should be supplied through local configuration or environment variables rather than committed to the repository.

## Validation

Run the focused tests without downloading model checkpoints:

```bash
uv run pytest src/openpi/models/pi0_fast_nc_test.py \
  src/openpi/models/tokenizer_test.py \
  src/openpi/transforms_test.py
```

The full upstream test suite is available through `uv run pytest`. Some model tests allocate full model structures, require substantially more memory, or are marked manual. The public CI workflow therefore runs the lightweight unit suite above plus the remaining non-model utility tests.

## Repository scope

This release intentionally excludes virtual environments, caches, datasets, videos, evaluation outputs, checkpoints, logs, W&B runs, compiled bytecode, private launch scripts, and activation dumps. Source examples use placeholders or CLI arguments rather than machine-specific paths.
