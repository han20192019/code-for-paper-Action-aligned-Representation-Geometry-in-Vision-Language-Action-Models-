import torch

from nc_dp.models import ConditionalUnet1D


def test_unet_preserves_prediction_horizon() -> None:
    model = ConditionalUnet1D(
        input_dim=7,
        global_cond_dim=20,
        diffusion_step_embed_dim=16,
        down_dims=(16, 32, 64),
        groups=8,
    )
    sample = torch.randn(2, 16, 7)
    condition = torch.randn(2, 20)
    output = model(sample, torch.tensor([1, 2]), condition)
    assert output.shape == sample.shape
