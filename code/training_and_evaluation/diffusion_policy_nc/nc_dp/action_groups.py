"""Offline k-means action grouping for NC-regularized diffusion policies."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch


def validate_actions(actions: np.ndarray) -> np.ndarray:
    if actions.ndim != 2 or 0 in actions.shape:
        raise ValueError(f"Expected a nonempty (N, action_dim) array, got {actions.shape}.")
    if not np.issubdtype(actions.dtype, np.number):
        raise TypeError(f"Actions must be numeric, got {actions.dtype}.")
    if not np.isfinite(actions).all():
        raise ValueError("Actions contain NaN or infinite values.")
    return np.ascontiguousarray(actions, dtype=np.float32)


def load_actions(path: str | Path, key: str = "all_actions") -> np.ndarray:
    loaded: Any = np.load(path, allow_pickle=True)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        if key not in loaded:
            raise KeyError(f"{path} has keys {list(loaded.keys())}, not {key!r}.")
        actions = loaded[key]
    elif isinstance(loaded, np.ndarray) and loaded.dtype == object and loaded.shape == ():
        mapping = loaded.item()
        if key not in mapping:
            raise KeyError(f"{path} has keys {list(mapping)}, not {key!r}.")
        actions = mapping[key]
    else:
        actions = loaded
    return validate_actions(np.asarray(actions))


def standardize_libero_actions(actions: np.ndarray) -> np.ndarray:
    actions = validate_actions(actions).copy()
    gripper = np.clip(actions[..., -1:], 0.0, 1.0)
    actions[..., -1:] = 1.0 - gripper
    return actions


def squared_distances(
    x: torch.Tensor, centers: torch.Tensor, batch_size: int = 65536
) -> torch.Tensor:
    center_norm = (centers * centers).sum(dim=1).unsqueeze(0)
    chunks = []
    for start in range(0, x.shape[0], batch_size):
        batch = x[start : start + batch_size]
        distances = (
            (batch * batch).sum(dim=1, keepdim=True)
            + center_norm
            - 2.0 * batch @ centers.T
        )
        chunks.append(distances.clamp_min_(0.0))
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def fit_kmeans(
    actions: torch.Tensor,
    *,
    num_clusters: int = 64,
    num_iters: int = 200,
    seed: int = 0,
    batch_size: int = 65536,
) -> tuple[torch.Tensor, torch.Tensor]:
    if actions.ndim != 2:
        raise ValueError(f"Expected (N, action_dim), got {actions.shape}.")
    if not 0 < num_clusters <= actions.shape[0]:
        raise ValueError("num_clusters must be in [1, number of actions].")
    if num_iters <= 0 or batch_size <= 0:
        raise ValueError("num_iters and batch_size must be positive.")

    generator = torch.Generator(device=actions.device)
    generator.manual_seed(seed)
    initial_indices = torch.randperm(
        actions.shape[0], generator=generator, device=actions.device
    )[:num_clusters]
    centers = actions[initial_indices].clone()

    for _ in range(num_iters):
        labels = squared_distances(actions, centers, batch_size).argmin(dim=1)
        new_centers = torch.zeros_like(centers)
        counts = torch.bincount(labels, minlength=num_clusters)
        new_centers.index_add_(0, labels, actions)
        nonempty = counts > 0
        new_centers[nonempty] /= counts[nonempty, None]
        num_empty = int((~nonempty).sum())
        if num_empty:
            replacements = torch.randperm(
                actions.shape[0], generator=generator, device=actions.device
            )[:num_empty]
            new_centers[~nonempty] = actions[replacements]
        centers = new_centers

    labels = squared_distances(actions, centers, batch_size).argmin(dim=1)
    return centers, labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit fixed auxiliary action groups.")
    parser.add_argument("--input", required=True, help="NPY/NPZ action or dataset file")
    parser.add_argument("--output", required=True, help="Output .npz archive")
    parser.add_argument("--key", default="all_actions")
    parser.add_argument("--clusters", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=65536)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--libero-gripper", action="store_true")
    args = parser.parse_args()

    actions_np = load_actions(args.input, args.key)
    if args.libero_gripper:
        actions_np = standardize_libero_actions(actions_np)
    actions = torch.from_numpy(actions_np).to(args.device)
    centers, labels = fit_kmeans(
        actions,
        num_clusters=args.clusters,
        num_iters=args.iterations,
        seed=args.seed,
        batch_size=args.batch_size,
    )
    offsets = actions - centers[labels]
    counts = torch.bincount(labels, minlength=args.clusters)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        token_ids=labels.cpu().numpy().astype(np.int64),
        offsets=offsets.cpu().numpy().astype(np.float32),
        cluster_centers=centers.cpu().numpy().astype(np.float32),
        cluster_counts=counts.cpu().numpy().astype(np.int64),
        num_clusters=np.asarray(args.clusters, dtype=np.int64),
        action_dim=np.asarray(actions.shape[1], dtype=np.int64),
        seed=np.asarray(args.seed, dtype=np.int64),
    )
    print(f"Saved {actions.shape[0]} assignments and {args.clusters} centers to {output}")


if __name__ == "__main__":
    main()
