# OpenPI Workflows

This directory contains the OpenPI components used by the paper.

## NC-regularized π₀-FAST

`nc_regularization/` is the primary source-only training release. It is a complete OpenPI fork with a narrow NC extension for π₀-FAST:

- FAST action-token IDs and masks are carried through tokenization and data transforms.
- NC1 and generalized-NC2 are applied to final hidden states aligned with valid ground-truth action tokens.
- The regularizer is configurable and disabled by setting `nc_loss_weight=0`.
- Focused tests cover the NC loss, tokenizer metadata, and transforms.
- Standard OpenPI training, serving, examples, and the lightweight client are retained.

Install and run the focused validation from `nc_regularization/`:

```bash
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
uv run pytest src/openpi/models/pi0_fast_nc_test.py \
  src/openpi/models/tokenizer_test.py \
  src/openpi/transforms_test.py
```

The full configuration and training commands are documented in `nc_regularization/README.md`.

## Other released OpenPI components

| Directory | Purpose |
|---|---|
| `for_training/` | Original task-specific training scripts retained from the paper experiments |
| `for_evaluation/` | Evaluation and policy-serving workflow |
| `analysis_nc_spatial/` | Saved-representation and NC geometry analysis |

These legacy experiment directories preserve their original task organization. New NC-regularized π₀-FAST training should start from `nc_regularization/`.
