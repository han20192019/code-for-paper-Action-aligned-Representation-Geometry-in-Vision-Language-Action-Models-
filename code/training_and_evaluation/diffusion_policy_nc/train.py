#!/usr/bin/env python3
"""Train the NC-regularized diffusion policy."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from diffusers import DDPMScheduler
from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from nc_dp.datasets import LiberoRLDataset, ManiSkillNPYDataset
from nc_dp.models import ConditionalUnet1D, DinoV2Encoder, LanguageProjector, ResNetEncoder
from nc_dp.nc_regularization import NCRegularizer, nc_weight_at_epoch


def expand_environment(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expanduser(os.path.expandvars(value))
    if isinstance(value, list):
        return [expand_environment(item) for item in value]
    if isinstance(value, dict):
        return {key: expand_environment(item) for key, item in value.items()}
    return value


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_dataset(config: dict[str, Any]):
    data = config["data"]
    common = {
        "dataset_path": data["path"],
        "action_groups_path": data["action_groups"],
        "pred_horizon": int(data.get("pred_horizon", 16)),
        "obs_horizon": int(data.get("obs_horizon", 2)),
        "action_horizon": int(data.get("action_horizon", 8)),
        "image_size": int(data.get("image_size", 112)),
        "num_demos": int(data.get("num_demos", -1)),
    }
    dataset_type = data["type"]
    if dataset_type == "maniskill_npy":
        return ManiSkillNPYDataset(**common), False
    if dataset_type == "libero_rlds":
        common.update(
            suite=data.get("suite", "libero_goal"),
            version=str(data.get("version", "1.0.0")),
        )
        return LiberoRLDataset(**common), True
    raise ValueError(f"Unsupported data.type: {dataset_type!r}.")


def save_checkpoint(
    output_dir: Path,
    epoch: int,
    networks: nn.ModuleDict,
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any,
    config: dict[str, Any],
    stats: dict[str, Any],
) -> None:
    checkpoint_dir = output_dir / f"checkpoint_epoch_{epoch}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "networks": networks.state_dict(),
            "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
        },
        checkpoint_dir / "training_state.pt",
    )
    with (checkpoint_dir / "metadata.json").open("w") as handle:
        json.dump({"config": config, "stats": jsonable(stats)}, handle, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="YAML experiment configuration")
    parser.add_argument("--num-demos", type=int, help="Override data.num_demos")
    parser.add_argument("--nc-weight", type=float, help="Override nc.initial_weight")
    parser.add_argument("--output-dir", help="Override training.output_dir")
    parser.add_argument("--seed", type=int, help="Override training.seed")
    parser.add_argument("--data-path", help="Override data.path")
    parser.add_argument("--action-groups", help="Override data.action_groups")
    parser.add_argument("--vision-encoder", help="Override model.vision_encoder")
    args = parser.parse_args()

    with open(args.config) as handle:
        config = expand_environment(yaml.safe_load(handle))
    if args.num_demos is not None:
        config["data"]["num_demos"] = args.num_demos
    if args.nc_weight is not None:
        config["nc"]["initial_weight"] = args.nc_weight
    if args.output_dir is not None:
        config["training"]["output_dir"] = args.output_dir
    if args.seed is not None:
        config["training"]["seed"] = args.seed
    if args.data_path is not None:
        config["data"]["path"] = args.data_path
    if args.action_groups is not None:
        config["data"]["action_groups"] = args.action_groups
    if args.vision_encoder is not None:
        config["model"]["vision_encoder"] = args.vision_encoder

    training = config["training"]
    seed = int(training.get("seed", 0))
    set_seed(seed)
    device = torch.device(training.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    output_dir = Path(training["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "resolved_config.yaml").open("w") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)

    dataset, use_language = build_dataset(config)
    generator = torch.Generator().manual_seed(seed)
    dataloader = DataLoader(
        dataset,
        batch_size=int(training.get("batch_size", 64)),
        shuffle=True,
        num_workers=int(training.get("num_workers", 4)),
        pin_memory=device.type == "cuda",
        persistent_workers=int(training.get("num_workers", 4)) > 0,
        generator=generator,
    )
    first_batch = next(iter(dataloader))
    obs_horizon = int(config["data"].get("obs_horizon", 2))
    action_dim = int(first_batch["action"].shape[-1])
    state_dim = int(first_batch["agent_pos"].shape[-1])

    vision_encoder_name = config["model"].get("vision_encoder", "dinov2_vitb14")
    if vision_encoder_name == "dinov2_vitb14":
        vision_encoder = DinoV2Encoder(
            model_name=vision_encoder_name,
            image_size=int(config["data"].get("image_size", 112)),
        )
    elif vision_encoder_name == "resnet18":
        if use_language:
            raise ValueError("The released LIBERO experiments use DINOv2, not ResNet-18.")
        vision_encoder = ResNetEncoder(pretrained=bool(config["model"].get("pretrained", True)))
    else:
        raise ValueError(f"Unsupported vision encoder: {vision_encoder_name!r}.")
    networks = nn.ModuleDict({"vision_encoder": vision_encoder})
    language_dim = 0
    if use_language:
        language_input_dim = int(first_batch["instruction"].shape[-1])
        language_dim = int(config["model"].get("language_dim", 512))
        networks["language_projector"] = LanguageProjector(
            input_dim=language_input_dim, output_dim=language_dim
        )
    observation_dim = vision_encoder.feature_dim + state_dim + language_dim
    networks["noise_predictor"] = ConditionalUnet1D(
        input_dim=action_dim, global_cond_dim=observation_dim * obs_horizon
    )
    networks.to(device)

    diffusion = DDPMScheduler(
        num_train_timesteps=int(config["model"].get("diffusion_steps", 100)),
        beta_schedule="squaredcos_cap_v2",
        clip_sample=True,
        prediction_type="epsilon",
    )
    nc_config = config["nc"]
    nc_regularizer = NCRegularizer(
        nc1_weight=float(nc_config.get("nc1_weight", 1.0)),
        gnc2_weight=float(nc_config.get("gnc2_weight", 1.0)),
        nc1_k=float(nc_config.get("nc1_k", 0.0)),
        min_samples_per_class=int(nc_config.get("min_samples_per_class", 2)),
        eps=float(nc_config.get("eps", 1e-6)),
    )
    optimizer = torch.optim.AdamW(
        networks.parameters(),
        lr=float(training.get("learning_rate", 1e-4)),
        weight_decay=float(training.get("weight_decay", 1e-6)),
    )
    epochs = int(training.get("epochs", 300))
    scheduler_epochs = int(training.get("scheduler_epochs", 3050))
    lr_scheduler = get_scheduler(
        "cosine",
        optimizer=optimizer,
        num_warmup_steps=int(training.get("warmup_steps", 500)),
        num_training_steps=len(dataloader) * scheduler_epochs,
    )
    ema = EMAModel(parameters=networks.parameters(), power=0.75)

    wandb_run = None
    if training.get("wandb", False):
        import wandb

        wandb_run = wandb.init(
            project=training.get("wandb_project", "nc-diffusion-policy"),
            entity=training.get("wandb_entity"),
            name=training.get("run_name"),
            config=config,
        )

    metrics_path = output_dir / "metrics.jsonl"
    save_epochs = set(int(epoch) for epoch in training.get("save_epochs", [epochs]))
    nc_feature = nc_config.get("feature", "observation" if use_language else "visual")
    if nc_feature not in {"visual", "observation"}:
        raise ValueError("nc.feature must be 'visual' or 'observation'.")

    for epoch in tqdm(range(1, epochs + 1), desc="Epoch"):
        networks.train()
        nc_coefficient = nc_weight_at_epoch(
            epoch,
            float(nc_config.get("initial_weight", 0.0)),
            int(nc_config.get("decay_start_epoch", 20)),
            int(nc_config.get("decay_epochs", 300)),
        )
        sums = {"loss": 0.0, "noise_loss": 0.0, "nc_loss": 0.0, "nc1": 0.0, "gnc2": 0.0}
        batches = 0
        for batch in tqdm(dataloader, desc="Batch", leave=False):
            images = batch["image"][:, :obs_horizon].to(device, dtype=torch.float32)
            states = batch["agent_pos"][:, :obs_horizon].to(device, dtype=torch.float32)
            actions = batch["action"].to(device, dtype=torch.float32)
            labels = batch["action_group"][:, :obs_horizon].to(device, dtype=torch.long)
            batch_size = actions.shape[0]

            visual_features = networks["vision_encoder"](images.flatten(end_dim=1))
            visual_features = visual_features.reshape(batch_size, obs_horizon, -1)
            feature_parts = [visual_features, states]
            if use_language:
                instructions = batch["instruction"][:, :obs_horizon].to(
                    device, dtype=torch.float32
                )
                feature_parts.append(networks["language_projector"](instructions))
            observation_features = torch.cat(feature_parts, dim=-1)
            observation_condition = observation_features.flatten(start_dim=1)

            noise = torch.randn_like(actions)
            timesteps = torch.randint(
                0,
                diffusion.config.num_train_timesteps,
                (batch_size,),
                device=device,
                dtype=torch.long,
            )
            noisy_actions = diffusion.add_noise(actions, noise, timesteps)
            prediction = networks["noise_predictor"](
                noisy_actions, timesteps, global_cond=observation_condition
            )
            noise_loss = nn.functional.mse_loss(prediction, noise)
            regularized_features = visual_features if nc_feature == "visual" else observation_features
            nc_terms = nc_regularizer(regularized_features, labels)
            loss = noise_loss + nc_coefficient * nc_terms["total"]

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            lr_scheduler.step()
            ema.step(networks.parameters())

            values = {
                "loss": float(loss.detach()),
                "noise_loss": float(noise_loss.detach()),
                "nc_loss": float(nc_terms["total"].detach()),
                "nc1": float(nc_terms["nc1"].detach()),
                "gnc2": float(nc_terms["gnc2"].detach()),
            }
            for key, value in values.items():
                sums[key] += value
            batches += 1

        epoch_metrics = {
            "epoch": epoch,
            **{key: value / batches for key, value in sums.items()},
            "nc_weight": nc_coefficient,
            "learning_rate": lr_scheduler.get_last_lr()[0],
        }
        with metrics_path.open("a") as handle:
            handle.write(json.dumps(epoch_metrics) + "\n")
        if wandb_run is not None:
            wandb_run.log(epoch_metrics)
        if epoch in save_epochs or epoch == epochs:
            save_checkpoint(output_dir, epoch, networks, ema, optimizer, lr_scheduler, config, dataset.stats)

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
