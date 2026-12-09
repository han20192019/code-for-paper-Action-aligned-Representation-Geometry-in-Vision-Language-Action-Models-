"""Dataset adapters for the ManiSkill NPY and LIBERO RLDS data."""

from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2


def create_sample_indices(
    episode_ends: np.ndarray,
    sequence_length: int,
    pad_before: int = 0,
    pad_after: int = 0,
) -> np.ndarray:
    indices = []
    for episode_index, end_index in enumerate(episode_ends):
        start_index = 0 if episode_index == 0 else int(episode_ends[episode_index - 1])
        episode_length = int(end_index) - start_index
        for index in range(-pad_before, episode_length - sequence_length + pad_after + 1):
            buffer_start = max(index, 0) + start_index
            buffer_end = min(index + sequence_length, episode_length) + start_index
            start_offset = buffer_start - (index + start_index)
            end_offset = index + sequence_length + start_index - buffer_end
            indices.append(
                (buffer_start, buffer_end, start_offset, sequence_length - end_offset)
            )
    return np.asarray(indices, dtype=np.int64)


def sample_sequence(
    data: dict[str, np.ndarray],
    sequence_length: int,
    buffer_start: int,
    buffer_end: int,
    sample_start: int,
    sample_end: int,
) -> dict[str, np.ndarray]:
    result = {}
    for key, values in data.items():
        sample = values[buffer_start:buffer_end]
        if sample_start == 0 and sample_end == sequence_length:
            result[key] = sample
            continue
        padded = np.zeros((sequence_length, *values.shape[1:]), dtype=values.dtype)
        if sample_start > 0:
            padded[:sample_start] = sample[0]
        if sample_end < sequence_length:
            padded[sample_end:] = sample[-1]
        padded[sample_start:sample_end] = sample
        result[key] = padded
    return result


def data_stats(values: np.ndarray) -> dict[str, np.ndarray]:
    flat = values.reshape(-1, values.shape[-1])
    return {"min": flat.min(axis=0), "max": flat.max(axis=0)}


def normalize_data(values: np.ndarray, stats: dict[str, np.ndarray]) -> np.ndarray:
    denominator = stats["max"] - stats["min"]
    denominator = np.where(np.abs(denominator) < 1e-6, 1.0, denominator)
    return ((values - stats["min"]) / denominator * 2.0 - 1.0).astype(np.float32)


def load_action_groups(path: str | Path, required_frames: int) -> np.ndarray:
    archive: Any = np.load(path, allow_pickle=False)
    if isinstance(archive, np.lib.npyio.NpzFile):
        for key in ("token_ids", "action_token", "action_tokens", "labels"):
            if key in archive:
                labels = archive[key]
                break
        else:
            raise KeyError(f"No action-group labels in {path}; found {list(archive.keys())}.")
    else:
        labels = archive
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if labels.shape[0] < required_frames:
        raise ValueError(
            f"{path} has {labels.shape[0]} labels but the dataset needs {required_frames}."
        )
    return labels[:required_frames]


def image_transform(image_size: int) -> v2.Compose:
    return v2.Compose(
        (
            v2.ToImage(),
            v2.ToDtype(torch.uint8, scale=True),
            v2.Resize(image_size),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        )
    )


class SequenceDataset(Dataset[dict[str, np.ndarray]]):
    def _initialize(
        self,
        *,
        arrays: dict[str, np.ndarray],
        episode_ends: np.ndarray,
        pred_horizon: int,
        obs_horizon: int,
        action_horizon: int,
        image_size: int,
        stats: dict[str, dict[str, np.ndarray]] | None = None,
    ) -> None:
        self.pred_horizon = pred_horizon
        self.obs_horizon = obs_horizon
        self.indices = create_sample_indices(
            episode_ends,
            pred_horizon,
            pad_before=obs_horizon - 1,
            pad_after=action_horizon - 1,
        )
        if stats is None:
            stats = {
                "agent_pos": data_stats(arrays["agent_pos"]),
                "action": data_stats(arrays["action"]),
            }
        self.stats = stats
        arrays["agent_pos"] = normalize_data(arrays["agent_pos"], stats["agent_pos"])
        arrays["action"] = normalize_data(arrays["action"], stats["action"])
        self.arrays = arrays
        self.transform = image_transform(image_size)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        buffer_start, buffer_end, sample_start, sample_end = self.indices[index]
        sample = sample_sequence(
            self.arrays,
            self.pred_horizon,
            int(buffer_start),
            int(buffer_end),
            int(sample_start),
            int(sample_end),
        )
        images = [
            self.transform(image).numpy()
            for image in sample["image"][: self.obs_horizon]
        ]
        sample["image"] = np.stack(images).astype(np.float32)
        sample["agent_pos"] = sample["agent_pos"][: self.obs_horizon]
        sample["action_group"] = sample["action_group"][: self.obs_horizon]
        if "instruction" in sample:
            sample["instruction"] = sample["instruction"][: self.obs_horizon]
        return sample


class ManiSkillNPYDataset(SequenceDataset):
    def __init__(
        self,
        dataset_path: str | Path,
        action_groups_path: str | Path,
        *,
        pred_horizon: int = 16,
        obs_horizon: int = 2,
        action_horizon: int = 8,
        image_size: int = 112,
        num_demos: int = -1,
    ) -> None:
        root = np.load(dataset_path, allow_pickle=True).item()
        required = {"end_frames", "all_actions", "all_agent_pose", "all_images"}
        missing = required.difference(root)
        if missing:
            raise KeyError(f"{dataset_path} is missing {sorted(missing)}.")
        episode_ends = np.asarray(root["end_frames"], dtype=np.int64)
        if num_demos > 0:
            episode_ends = episode_ends[:num_demos]
        frame_count = int(episode_ends[-1])
        arrays = {
            "agent_pos": np.asarray(root["all_agent_pose"][:frame_count], dtype=np.float32),
            "action": np.asarray(root["all_actions"][:frame_count], dtype=np.float32),
            "image": np.asarray(root["all_images"][:frame_count]),
            "action_group": load_action_groups(action_groups_path, frame_count),
        }
        self._initialize(
            arrays=arrays,
            episode_ends=episode_ends,
            pred_horizon=pred_horizon,
            obs_horizon=obs_horizon,
            action_horizon=action_horizon,
            image_size=image_size,
        )


def standardize_libero_action(actions: np.ndarray) -> np.ndarray:
    actions = np.asarray(actions, dtype=np.float32).copy()
    actions[..., -1:] = 1.0 - np.clip(actions[..., -1:], 0.0, 1.0)
    return actions


def libero_state_to_agent_pos(states: np.ndarray) -> np.ndarray:
    states = np.asarray(states, dtype=np.float32)
    padding = np.zeros((*states.shape[:-1], 1), dtype=np.float32)
    return np.concatenate((states[..., :6], padding, states[..., -2:]), axis=-1)


def resolve_libero_builder_dir(
    dataset_path: str | Path, suite: str = "libero_goal", version: str = "1.0.0"
) -> str:
    dataset_path = os.path.expanduser(str(dataset_path))
    candidates = (
        dataset_path,
        os.path.join(dataset_path, version),
        os.path.join(dataset_path, f"{suite}_no_noops", version),
    )
    for candidate in candidates:
        if os.path.exists(os.path.join(candidate, "features.json")):
            return candidate
    matches = glob.glob(os.path.join(dataset_path, "*_no_noops", version, "features.json"))
    if len(matches) == 1:
        return os.path.dirname(matches[0])
    raise FileNotFoundError(f"Could not resolve a LIBERO TFDS builder under {dataset_path}.")


def _load_clip_encoder():
    try:
        import clip
    except ImportError as error:
        raise ImportError(
            "LIBERO training requires OpenAI CLIP. Install the 'libero' extra."
        ) from error
    model, _ = clip.load("ViT-B/32", device="cpu")
    model.eval()
    return clip, model


class LiberoRLDataset(SequenceDataset):
    def __init__(
        self,
        dataset_path: str | Path,
        action_groups_path: str | Path,
        *,
        suite: str = "libero_goal",
        version: str = "1.0.0",
        pred_horizon: int = 16,
        obs_horizon: int = 2,
        action_horizon: int = 8,
        image_size: int = 112,
        num_demos: int = 100,
    ) -> None:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf
        import tensorflow_datasets as tfds

        try:
            tf.config.set_visible_devices([], "GPU")
        except RuntimeError:
            pass
        clip, clip_model = _load_clip_encoder()
        builder_dir = resolve_libero_builder_dir(dataset_path, suite, version)
        split = "train" if num_demos <= 0 else f"train[:{num_demos}]"
        episodes = tfds.builder_from_directory(builder_dir).as_dataset(
            split=split, shuffle_files=False
        )

        images_list = []
        states_list = []
        actions_list = []
        instructions_list = []
        episode_ends = []
        instruction_cache: dict[str, np.ndarray] = {}
        frame_count = 0
        for episode in episodes:
            steps = list(tfds.as_numpy(episode["steps"]))
            if not steps:
                continue
            images = np.stack([step["observation"]["image"] for step in steps])
            states = np.stack([step["observation"]["state"] for step in steps])
            actions = standardize_libero_action(
                np.stack([step["action"] for step in steps])
            )
            instruction_value = steps[0]["language_instruction"]
            instruction = (
                instruction_value.decode("utf-8")
                if isinstance(instruction_value, bytes)
                else str(instruction_value)
            )
            if instruction not in instruction_cache:
                tokens = clip.tokenize([instruction])
                with torch.no_grad():
                    embedding = clip_model.encode_text(tokens).float()
                    embedding = embedding / embedding.norm(dim=-1, keepdim=True)
                instruction_cache[instruction] = embedding[0].numpy().astype(np.float32)
            instruction_array = np.tile(instruction_cache[instruction], (len(steps), 1))
            images_list.append(images)
            states_list.append(libero_state_to_agent_pos(states))
            actions_list.append(actions)
            instructions_list.append(instruction_array)
            frame_count += len(steps)
            episode_ends.append(frame_count)

        if not episode_ends:
            raise ValueError(f"No episodes found in {builder_dir} for {split}.")
        arrays = {
            "agent_pos": np.concatenate(states_list),
            "action": np.concatenate(actions_list),
            "image": np.concatenate(images_list),
            "instruction": np.concatenate(instructions_list),
            "action_group": load_action_groups(action_groups_path, frame_count),
        }
        self._initialize(
            arrays=arrays,
            episode_ends=np.asarray(episode_ends, dtype=np.int64),
            pred_horizon=pred_horizon,
            obs_horizon=obs_horizon,
            action_horizon=action_horizon,
            image_size=image_size,
        )
