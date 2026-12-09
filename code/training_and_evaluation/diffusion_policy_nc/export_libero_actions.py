#!/usr/bin/env python3
"""Export frame-aligned LIBERO actions for offline auxiliary grouping."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from nc_dp.datasets import resolve_libero_builder_dir, standardize_libero_action


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="LIBERO RLDS root or builder directory")
    parser.add_argument("--output", required=True, help="Output .npy action array")
    parser.add_argument("--suite", default="libero_goal")
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument("--num-demos", type=int, default=100)
    args = parser.parse_args()

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    import tensorflow_datasets as tfds

    try:
        tf.config.set_visible_devices([], "GPU")
    except RuntimeError:
        pass
    builder_dir = resolve_libero_builder_dir(args.dataset, args.suite, args.version)
    split = "train" if args.num_demos <= 0 else f"train[:{args.num_demos}]"
    dataset = tfds.builder_from_directory(builder_dir).as_dataset(
        split=split, shuffle_files=False
    )
    action_episodes = []
    for episode in dataset:
        steps = list(tfds.as_numpy(episode["steps"]))
        if steps:
            action_episodes.append(
                standardize_libero_action(np.stack([step["action"] for step in steps]))
            )
    if not action_episodes:
        raise ValueError(f"No actions found in {builder_dir} for {split}.")
    actions = np.concatenate(action_episodes).astype(np.float32)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, actions)
    print(f"Saved {actions.shape} standardized actions to {output}")


if __name__ == "__main__":
    main()
