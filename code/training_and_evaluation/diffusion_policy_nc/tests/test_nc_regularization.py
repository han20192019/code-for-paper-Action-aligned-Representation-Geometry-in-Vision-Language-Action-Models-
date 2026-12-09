import pytest
import torch

from nc_dp.nc_regularization import nc_weight_at_epoch, neural_collapse_loss


def test_loss_is_finite_and_differentiable() -> None:
    features = torch.randn(8, 2, 6, requires_grad=True)
    labels = torch.tensor([[0, 0], [0, 0], [1, 1], [1, 1], [2, 2], [2, 2], [3, 3], [3, 3]])
    terms = neural_collapse_loss(features, labels)
    assert torch.isfinite(terms["total"])
    terms["total"].backward()
    assert features.grad is not None
    assert torch.isfinite(features.grad).all()


def test_single_class_returns_graph_connected_zero() -> None:
    features = torch.randn(4, 3, requires_grad=True)
    terms = neural_collapse_loss(features, torch.zeros(4, dtype=torch.long))
    assert terms["total"].item() == 0.0
    terms["total"].backward()
    assert features.grad is not None


def test_weight_schedule() -> None:
    assert nc_weight_at_epoch(20, 0.05) == pytest.approx(0.05)
    assert nc_weight_at_epoch(170, 0.05) == pytest.approx(0.025)
    assert nc_weight_at_epoch(320, 0.05) == pytest.approx(0.0)
