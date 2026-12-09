"""Networks for the image-conditioned diffusion policy."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torchvision
from torch import nn
from torch.nn import functional as F


class DinoV2Encoder(nn.Module):
    feature_dim = 768

    def __init__(self, model_name: str = "dinov2_vitb14", image_size: int = 112) -> None:
        super().__init__()
        self.backbone = torch.hub.load("facebookresearch/dinov2", model_name)
        self.image_size = image_size

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.shape[-2:] != (self.image_size, self.image_size):
            images = F.interpolate(
                images,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )
        features = self.backbone.forward_features(images)
        if isinstance(features, dict):
            return features["x_norm_clstoken"]
        return features


def _replace_batch_norm_with_group_norm(module: nn.Module) -> nn.Module:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            groups = max(child.num_features // 16, 1)
            setattr(module, name, nn.GroupNorm(groups, child.num_features))
        else:
            _replace_batch_norm_with_group_norm(child)
    return module


class ResNetEncoder(nn.Module):
    feature_dim = 512

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = "IMAGENET1K_V1" if pretrained else None
        backbone = torchvision.models.resnet18(weights=weights)
        backbone.fc = nn.Identity()
        self.backbone = _replace_batch_norm_with_group_norm(backbone)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.backbone(images)


class LanguageProjector(nn.Module):
    def __init__(
        self,
        input_dim: int = 512,
        output_dim: int = 512,
        hidden_dims: Sequence[int] = (512, 512),
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend((nn.Linear(current_dim, hidden_dim), nn.ReLU()))
            current_dim = hidden_dim
        layers.append(nn.Linear(current_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        scale = math.log(10000) / (half_dim - 1)
        frequencies = torch.exp(
            torch.arange(half_dim, device=timesteps.device) * -scale
        )
        angles = timesteps[:, None] * frequencies[None, :]
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


class Conv1dBlock(nn.Module):
    def __init__(
        self, input_channels: int, output_channels: int, kernel_size: int, groups: int = 8
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(
                input_channels,
                output_channels,
                kernel_size,
                padding=kernel_size // 2,
            ),
            nn.GroupNorm(groups, output_channels),
            nn.Mish(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.block(inputs)


class ConditionalResidualBlock1D(nn.Module):
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        condition_dim: int,
        kernel_size: int = 3,
        groups: int = 8,
    ) -> None:
        super().__init__()
        self.output_channels = output_channels
        self.blocks = nn.ModuleList(
            (
                Conv1dBlock(input_channels, output_channels, kernel_size, groups),
                Conv1dBlock(output_channels, output_channels, kernel_size, groups),
            )
        )
        self.condition_encoder = nn.Sequential(
            nn.Mish(),
            nn.Linear(condition_dim, output_channels * 2),
            nn.Unflatten(-1, (-1, 1)),
        )
        self.residual = (
            nn.Conv1d(input_channels, output_channels, 1)
            if input_channels != output_channels
            else nn.Identity()
        )

    def forward(self, inputs: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        outputs = self.blocks[0](inputs)
        embedding = self.condition_encoder(condition).reshape(
            condition.shape[0], 2, self.output_channels, 1
        )
        scale, bias = embedding[:, 0], embedding[:, 1]
        outputs = self.blocks[1](scale * outputs + bias)
        return outputs + self.residual(inputs)


class ConditionalUnet1D(nn.Module):
    def __init__(
        self,
        input_dim: int,
        global_cond_dim: int,
        diffusion_step_embed_dim: int = 256,
        down_dims: Sequence[int] = (256, 512, 1024),
        kernel_size: int = 5,
        groups: int = 8,
    ) -> None:
        super().__init__()
        all_dims = [input_dim, *down_dims]
        pairs = list(zip(all_dims[:-1], all_dims[1:]))
        condition_dim = diffusion_step_embed_dim + global_cond_dim
        self.diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(diffusion_step_embed_dim),
            nn.Linear(diffusion_step_embed_dim, diffusion_step_embed_dim * 4),
            nn.Mish(),
            nn.Linear(diffusion_step_embed_dim * 4, diffusion_step_embed_dim),
        )
        self.down_modules = nn.ModuleList()
        for index, (dim_in, dim_out) in enumerate(pairs):
            is_last = index == len(pairs) - 1
            self.down_modules.append(
                nn.ModuleList(
                    (
                        ConditionalResidualBlock1D(
                            dim_in, dim_out, condition_dim, kernel_size, groups
                        ),
                        ConditionalResidualBlock1D(
                            dim_out, dim_out, condition_dim, kernel_size, groups
                        ),
                        nn.Identity()
                        if is_last
                        else nn.Conv1d(dim_out, dim_out, 3, 2, 1),
                    )
                )
            )
        middle_dim = all_dims[-1]
        self.middle_modules = nn.ModuleList(
            (
                ConditionalResidualBlock1D(
                    middle_dim, middle_dim, condition_dim, kernel_size, groups
                ),
                ConditionalResidualBlock1D(
                    middle_dim, middle_dim, condition_dim, kernel_size, groups
                ),
            )
        )
        self.up_modules = nn.ModuleList()
        for dim_in, dim_out in reversed(pairs[1:]):
            self.up_modules.append(
                nn.ModuleList(
                    (
                        ConditionalResidualBlock1D(
                            dim_out * 2, dim_in, condition_dim, kernel_size, groups
                        ),
                        ConditionalResidualBlock1D(
                            dim_in, dim_in, condition_dim, kernel_size, groups
                        ),
                        nn.ConvTranspose1d(dim_in, dim_in, 4, 2, 1),
                    )
                )
            )
        self.final = nn.Sequential(
            Conv1dBlock(down_dims[0], down_dims[0], kernel_size, groups),
            nn.Conv1d(down_dims[0], input_dim, 1),
        )

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor | float | int,
        global_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        sample = sample.moveaxis(-1, -2)
        if not torch.is_tensor(timestep):
            timesteps = torch.tensor([timestep], dtype=torch.long, device=sample.device)
        elif timestep.ndim == 0:
            timesteps = timestep[None].to(sample.device)
        else:
            timesteps = timestep.to(sample.device)
        timesteps = timesteps.expand(sample.shape[0])
        condition = self.diffusion_step_encoder(timesteps)
        if global_cond is not None:
            condition = torch.cat((condition, global_cond), dim=-1)

        outputs = sample
        skips: list[torch.Tensor] = []
        for first, second, downsample in self.down_modules:
            outputs = second(first(outputs, condition), condition)
            skips.append(outputs)
            outputs = downsample(outputs)
        for middle in self.middle_modules:
            outputs = middle(outputs, condition)
        for first, second, upsample in self.up_modules:
            outputs = first(torch.cat((outputs, skips.pop()), dim=1), condition)
            outputs = upsample(second(outputs, condition))
        return self.final(outputs).moveaxis(-1, -2)
