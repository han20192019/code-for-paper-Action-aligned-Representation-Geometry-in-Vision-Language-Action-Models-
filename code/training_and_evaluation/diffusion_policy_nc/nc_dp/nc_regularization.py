"""Differentiable NC1 and generalized-NC2 losses used in the paper."""

from __future__ import annotations

from typing import TypedDict

import torch
from torch import nn


class NCLossTerms(TypedDict):
    total: torch.Tensor
    nc1: torch.Tensor
    gnc2: torch.Tensor
    num_classes: int
    num_nc1_classes: int


def neural_collapse_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    *,
    nc1_weight: float = 1.0,
    gnc2_weight: float = 1.0,
    nc1_k: float = 0.0,
    min_samples_per_class: int = 2,
    eps: float = 1e-6,
) -> NCLossTerms:
    """Compute the minibatch NC1 and generalized-NC2 regularizers."""
    if features.ndim < 2:
        raise ValueError(f"Expected features with shape (..., D), got {features.shape}.")
    if min_samples_per_class < 1:
        raise ValueError("min_samples_per_class must be positive.")

    features = features.float().reshape(-1, features.shape[-1])
    labels = labels.reshape(-1).to(device=features.device, dtype=torch.long)
    if features.shape[0] != labels.shape[0]:
        raise ValueError(
            "Feature/label length mismatch: "
            f"{features.shape[0]} features versus {labels.shape[0]} labels."
        )

    zero = features.sum() * 0.0
    unique_labels, inverse, counts = torch.unique(
        labels, sorted=True, return_inverse=True, return_counts=True
    )
    num_classes = int(unique_labels.numel())
    if num_classes < 2:
        return {
            "total": zero,
            "nc1": zero,
            "gnc2": zero,
            "num_classes": num_classes,
            "num_nc1_classes": 0,
        }

    class_means = torch.stack(
        [features[inverse == class_index].mean(dim=0) for class_index in range(num_classes)]
    )
    global_mean = features.mean(dim=0, keepdim=True)
    centered_means = class_means - global_mean
    normalized_means = centered_means / (
        centered_means.norm(dim=1, keepdim=True) + eps
    )
    pair_indices = torch.triu_indices(
        num_classes, num_classes, offset=1, device=features.device
    )
    left, right = pair_indices
    pair_distances = (
        normalized_means[left] - normalized_means[right]
    ).norm(dim=1).clamp_min(eps)
    log_inverse_distances = -torch.log(pair_distances)
    gnc2 = log_inverse_distances.std(unbiased=False) / (
        log_inverse_distances.mean().abs().clamp_min(eps)
    )

    valid_indices = torch.nonzero(
        counts >= min_samples_per_class, as_tuple=False
    ).flatten()
    num_nc1_classes = int(valid_indices.numel())
    if num_nc1_classes < 2:
        nc1 = zero
    else:
        nc1_means = []
        nc1_variances = []
        for class_index in valid_indices:
            class_features = features[inverse == class_index]
            class_mean = class_features.mean(dim=0)
            class_variance = (
                (class_features - class_mean).pow(2).sum(dim=1).mean()
            )
            nc1_means.append(class_mean)
            nc1_variances.append(class_variance)

        nc1_means_tensor = torch.stack(nc1_means)
        nc1_variances_tensor = torch.stack(nc1_variances)
        nc1_pairs = torch.triu_indices(
            num_nc1_classes, num_nc1_classes, offset=1, device=features.device
        )
        nc1_left, nc1_right = nc1_pairs
        mean_distance_sq = (
            nc1_means_tensor[nc1_left] - nc1_means_tensor[nc1_right]
        ).pow(2).sum(dim=1)
        pair_variance = (
            nc1_variances_tensor[nc1_left] + nc1_variances_tensor[nc1_right]
        ) / 2.0
        denominator = (mean_distance_sq + eps).pow(1.0 + nc1_k / 2.0)
        nc1 = (pair_variance / denominator).mean()

    total = nc1_weight * nc1 + gnc2_weight * gnc2
    return {
        "total": total,
        "nc1": nc1,
        "gnc2": gnc2,
        "num_classes": num_classes,
        "num_nc1_classes": num_nc1_classes,
    }


def nc_weight_at_epoch(
    epoch: int,
    initial_weight: float,
    decay_start_epoch: int = 20,
    decay_epochs: int = 300,
) -> float:
    """Return the piecewise-linear NC coefficient for a one-based epoch."""
    if epoch < 1:
        raise ValueError("epoch must be one-based and positive.")
    if epoch <= decay_start_epoch:
        return float(initial_weight)
    if decay_epochs <= 0:
        return 0.0
    progress = (epoch - decay_start_epoch) / float(decay_epochs)
    return float(initial_weight) * max(1.0 - progress, 0.0)


class NCRegularizer(nn.Module):
    def __init__(
        self,
        *,
        nc1_weight: float = 1.0,
        gnc2_weight: float = 1.0,
        nc1_k: float = 0.0,
        min_samples_per_class: int = 2,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.nc1_weight = nc1_weight
        self.gnc2_weight = gnc2_weight
        self.nc1_k = nc1_k
        self.min_samples_per_class = min_samples_per_class
        self.eps = eps

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> NCLossTerms:
        return neural_collapse_loss(
            features,
            labels,
            nc1_weight=self.nc1_weight,
            gnc2_weight=self.gnc2_weight,
            nc1_k=self.nc1_k,
            min_samples_per_class=self.min_samples_per_class,
            eps=self.eps,
        )
