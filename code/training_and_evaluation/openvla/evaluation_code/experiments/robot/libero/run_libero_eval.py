"""
run_libero_eval.py

Runs a model in a LIBERO simulation environment.

Usage:
    # OpenVLA:
    # IMPORTANT: Set `center_crop=True` if model is fine-tuned with augmentations
    python experiments/robot/libero/run_libero_eval.py \
        --model_family openvla \
        --pretrained_checkpoint <CHECKPOINT_PATH> \
        --task_suite_name [ libero_spatial | libero_object | libero_goal | libero_10 | libero_90 ] \
        --center_crop [ True | False ] \
        --run_id_note <OPTIONAL TAG TO INSERT INTO RUN ID FOR LOGGING> \
        --use_wandb [ True | False ] \
        --wandb_project <PROJECT> \
        --wandb_entity <ENTITY>
"""
import re
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union
import os
import draccus
import numpy as np
import tqdm
sys.path.append("/n/holylabs/LABS/hankyang_lab/Users/hqi/LIBERO")
from libero.libero import benchmark

import wandb

# Append current directory so that interpreter can find experiments.robot

sys.path.append("/n/holylabs/LABS/hankyang_lab/Users/hqi/02_12_2026_openvla/openvla")
from experiments.robot.libero.libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    quat2axisangle,
    save_rollout_video,
)
from experiments.robot.openvla_utils import get_processor
from experiments.robot.robot_utils import (
    DATE_TIME,
    get_action,
    get_image_resize_size,
    get_model,
    invert_gripper_action,
    normalize_gripper_action,
    set_seed_everywhere,
)


@dataclass
class GenerateConfig:
    # fmt: off

    #################################################################################################################
    # Model-specific parameters
    #################################################################################################################
    model_family: str = "openvla"                    # Model family
    pretrained_checkpoint: Union[str, Path] = ""     # Pretrained checkpoint path
    load_in_8bit: bool = False                       # (For OpenVLA only) Load with 8-bit quantization
    load_in_4bit: bool = False                       # (For OpenVLA only) Load with 4-bit quantization

    center_crop: bool = True                         # Center crop? (if trained w/ random crop image aug)

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = "libero_spatial"          # Task suite. Options: libero_spatial, libero_object, libero_goal, libero_10, libero_90
    num_steps_wait: int = 10                         # Number of steps to wait for objects to stabilize in sim
    num_trials_per_task: int = 10 #50                    # Number of rollouts per task

    #################################################################################################################
    # Utils
    #################################################################################################################
    run_id_note: Optional[str] = None                # Extra note to add in run ID for logging
    local_log_dir: str = "./experiments/logs_new"        # Local directory for eval logs

    use_wandb: bool = False                          # Whether to also log results in Weights & Biases
    wandb_project: str = "YOUR_WANDB_PROJECT"        # Name of W&B project to log to (use default!)
    wandb_entity: str = "YOUR_WANDB_ENTITY"          # Name of entity to log under

    seed: int = 7                                    # Random Seed (for reproducibility)

    # fmt: on


@draccus.wrap()
def eval_libero(cfg: GenerateConfig) -> None:
    assert cfg.pretrained_checkpoint is not None, "cfg.pretrained_checkpoint must not be None!"
    if "image_aug" in cfg.pretrained_checkpoint:
        assert cfg.center_crop, "Expecting `center_crop==True` because model was trained with image augmentations!"
    assert not (cfg.load_in_8bit and cfg.load_in_4bit), "Cannot use both 8-bit and 4-bit quantization!"

    # Set random seed
    set_seed_everywhere(cfg.seed)

    # [OpenVLA] Set action un-normalization key
    cfg.unnorm_key = cfg.task_suite_name

    # Load model
    model = get_model(cfg)
    
    import numpy as np
    #my modified part
    if cfg.unnorm_key not in model.norm_stats:
        print("added libero object")
        model.norm_stats['libero_object'] = {
            "action": {
                "mean": np.array([0.07096529, 0.13498852, -0.04601383, 0.00123520, 
                                0.00699884, -0.01502761, 0.46428999]),
                "std": np.array([0.26812354, 0.43846825, 0.44749743, 0.02444655,
                                0.04935551, 0.04210720, 0.49879149]),
                "max": np.array([0.9375, 0.89196426, 0.9375, 0.17678571,
                                0.35035715, 0.18107143, 1.0]),
                "min": np.array([-0.88392860, -0.9375, -0.9375, -0.15000001,
                                -0.29035714, -0.32892856, 0.0]),
                "q01": np.array([-0.53839284, -0.87589288, -0.9375, -0.06964286,
                                -0.11678571, -0.15964286, 0.0]),
                "q99": np.array([0.84642857, 0.84375, 0.9375, 0.08142857,
                                0.14892857, 0.08678571, 1.0]),
                "mask": np.array([True, True, True, True, True, True, False])
            },

            "proprio": {
                "mean": np.zeros(7),
                "std": np.zeros(7),
                "max": np.zeros(7),
                "min": np.zeros(7),
                "q01": np.zeros(7),
                "q99": np.zeros(7),
                "mask": None
            },

            "num_transitions": 66984,
            "num_trajectories": 454
        }
        
        print("added libero spatial")
        model.norm_stats['libero_spatial'] = {
            "action": {
                "mean": np.array([0.15312479, 0.13707277, -0.15526803, -0.00517645,
                                -0.01120874, -0.02019426, 0.45788181]),
                "std": np.array([0.41272709, 0.34724322, 0.50869220, 0.03726617,
                                0.07244450, 0.05762383, 0.49827874]),
                "max": np.array([0.9375, 0.9375, 0.9375, 0.19714285,
                                0.33642858, 0.375, 1.0]),
                "min": np.array([-0.9375, -0.9375, -0.9375, -0.1875,
                                -0.36750001, -0.36, 0.0]),
                "q01": np.array([-0.74547321, -0.66160715, -0.9375, -0.10714286,
                                -0.20678571, -0.18428572, 0.0]),
                "q99": np.array([0.9375, 0.87589288, 0.93214285, 0.10392857,
                                0.17678571, 0.14571428, 1.0]),
                "mask": np.array([True, True, True, True, True, True, False])
            },

            "proprio": {
                "mean": np.zeros(7),
                "std": np.zeros(7),
                "max": np.zeros(7),
                "min": np.zeros(7),
                "q01": np.zeros(7),
                "q99": np.zeros(7),
                "mask": None
            },

            "num_transitions": 52970,
            "num_trajectories": 432
        }
        
        print("added libero goal")
        model.norm_stats['libero_goal'] = {
            "action": {
                "mean": np.array([0.04721053, 0.02883525, -0.14858402, -0.00250101,
                                0.02640818, 0.02737981, 0.62999117]),
                "std": np.array([0.39688015, 0.34733874, 0.49239859, 0.05533143,
                                0.07844757, 0.10008802, 0.48270026]),
                "max": np.array([0.9375, 0.9375, 0.9375, 0.35571429,
                                0.375, 0.375, 1.0]),
                "min": np.array([-0.9375, -0.9375, -0.9375, -0.25821429,
                                -0.375, -0.28714284, 0.0]),
                "q01": np.array([-0.87857145, -0.75535715, -0.9375, -0.15107143,
                                -0.16392857, -0.13777500, 0.0]),
                "q99": np.array([0.9375, 0.91071427, 0.9375, 0.20357142,
                                0.26357144, 0.375, 1.0]),
                "mask": np.array([True, True, True, True, True, True, False])
            },

            "proprio": {
                "mean": np.zeros(7),
                "std": np.zeros(7),
                "max": np.zeros(7),
                "min": np.zeros(7),
                "q01": np.zeros(7),
                "q99": np.zeros(7),
                "mask": None
            },

            "num_transitions": 52042,
            "num_trajectories": 428
        }
        
        print("added libero 10")
        model.norm_stats['libero_10'] = {
            "action": {
                "mean": np.array([0.01820325, 0.05858374, -0.05592385, 0.00462693,
                                0.00289609, -0.00767313, 0.54578245]),
                "std": np.array([0.28254646, 0.35904667, 0.36738026, 0.03770703,
                                0.05429719, 0.08725255, 0.49815232]),
                "max": np.array([0.9375, 0.9375, 0.9375, 0.30000001,
                                0.29357144, 0.375, 1.0]),
                "min": np.array([-0.9375, -0.9375, -0.9375, -0.23642857,
                                -0.30535713, -0.36750001, 0.0]),
                "q01": np.array([-0.63482141, -0.77410716, -0.76339287, -0.0975,
                                -0.1482, -0.27428570, 0.0]),
                "q99": np.array([0.77142859, 0.84642857, 0.9375, 0.13928571,
                                0.15964286, 0.32464287, 1.0]),
                "mask": np.array([True, True, True, True, True, True, False])
            },

            "proprio": {
                "mean": np.zeros(7),
                "std": np.zeros(7),
                "max": np.zeros(7),
                "min": np.zeros(7),
                "q01": np.zeros(7),
                "q99": np.zeros(7),
                "mask": None
            },

            "num_transitions": 101469,
            "num_trajectories": 379
        }

    # [OpenVLA] Check that the model contains the action un-normalization key
    if cfg.model_family == "openvla":
        # In some cases, the key must be manually modified (e.g. after training on a modified version of the dataset
        # with the suffix "_no_noops" in the dataset name)
        if cfg.unnorm_key not in model.norm_stats and f"{cfg.unnorm_key}_no_noops" in model.norm_stats:
            cfg.unnorm_key = f"{cfg.unnorm_key}_no_noops"
        assert cfg.unnorm_key in model.norm_stats, f"Action un-norm key {cfg.unnorm_key} not found in VLA `norm_stats`!"

    # [OpenVLA] Get Hugging Face processor
    processor = None
    if cfg.model_family == "openvla":
        processor = get_processor(cfg)

    # Initialize local logging
    my_checkpoint_id = re.search(r'--(\d+)_chkpt', cfg.pretrained_checkpoint).group(1)

    run_id = f"EVAL-{cfg.task_suite_name}-{cfg.model_family}-CHECKPOINT-{my_checkpoint_id}"
    if cfg.run_id_note is not None:
        run_id += f"--{cfg.run_id_note}"
    os.makedirs(cfg.local_log_dir, exist_ok=True)
    local_log_filepath = os.path.join(cfg.local_log_dir, run_id + ".txt")
    log_file = open(local_log_filepath, "w")
    print(f"Logging to local log file: {local_log_filepath}")

    # Initialize Weights & Biases logging as well
    if cfg.use_wandb:
        wandb.init(
            entity=cfg.wandb_entity,
            project=cfg.wandb_project,
            name=run_id,
        )

    # Initialize LIBERO task suite
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[cfg.task_suite_name]()

    log_file.write(f"Checkpoint: {my_checkpoint_id}\n")
    num_tasks_in_suite = task_suite.n_tasks
    print(f"Task suite: {cfg.task_suite_name}")
    log_file.write(f"Task suite: {cfg.task_suite_name}\n")
    # Get expected image dimensions
    resize_size = get_image_resize_size(cfg)

    # Start evaluation
    total_episodes, total_successes = 0, 0

    for task_id in tqdm.tqdm(range(num_tasks_in_suite)):
        # Get task
        task = task_suite.get_task(task_id)

        # Get default LIBERO initial states
        initial_states = task_suite.get_task_init_states(task_id)

        # Initialize LIBERO environment and task description
        env, task_description = get_libero_env(task, cfg.model_family, resolution=256)

        # Start episodes
        task_episodes, task_successes = 0, 0
        for episode_idx in tqdm.tqdm(range(cfg.num_trials_per_task)):
            print(f"\nTask: {task_description}")
            log_file.write(f"\nTask: {task_description}\n")

            # Reset environment
            env.reset()

            # Set initial states
            obs = env.set_init_state(initial_states[episode_idx])

            # Setup
            t = 0
            replay_images = []
            if cfg.task_suite_name == "libero_spatial":
                max_steps = 220  # longest training demo has 193 steps
            elif cfg.task_suite_name == "libero_object":
                max_steps = 280  # longest training demo has 254 steps
            elif cfg.task_suite_name == "libero_goal":
                max_steps = 300  # longest training demo has 270 steps
            elif cfg.task_suite_name == "libero_10":
                max_steps = 520  # longest training demo has 505 steps
            elif cfg.task_suite_name == "libero_90":
                max_steps = 400  # longest training demo has 373 steps

            print(f"Starting episode {task_episodes+1}...")
            log_file.write(f"Starting episode {task_episodes+1}...\n")
            while t < max_steps + cfg.num_steps_wait:
                try:
                    # IMPORTANT: Do nothing for the first few timesteps because the simulator drops objects
                    # and we need to wait for them to fall
                    if t < cfg.num_steps_wait:
                        obs, reward, done, info = env.step(get_libero_dummy_action(cfg.model_family))
                        t += 1
                        continue

                    # Get preprocessed image
                    img = get_libero_image(obs, resize_size)

                    # Save preprocessed image for replay video
                    replay_images.append(img)

                    # Prepare observations dict
                    # Note: OpenVLA does not take proprio state as input
                    observation = {
                        "full_image": img,
                        "state": np.concatenate(
                            (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
                        ),
                    }

                    # Query model to get action
                    action = get_action(
                        cfg,
                        model,
                        observation,
                        task_description,
                        processor=processor,
                        episode_idx = episode_idx,
                        task_id = task_id,
                        checkpoint_id = re.search(r'--(\d+)_chkpt', cfg.pretrained_checkpoint).group(1)
                    )

                    # Normalize gripper action [0,1] -> [-1,+1] because the environment expects the latter
                    action = normalize_gripper_action(action, binarize=True)

                    # [OpenVLA] The dataloader flips the sign of the gripper action to align with other datasets
                    # (0 = close, 1 = open), so flip it back (-1 = open, +1 = close) before executing the action
                    if cfg.model_family == "openvla":
                        action = invert_gripper_action(action)

                    # Execute action in environment
                    obs, reward, done, info = env.step(action.tolist())
                    if done:
                        task_successes += 1
                        total_successes += 1
                        break
                    t += 1

                except Exception as e:
                    print(f"Caught exception: {e}")
                    log_file.write(f"Caught exception: {e}\n")
                    break

            task_episodes += 1
            total_episodes += 1

            # # Save a replay video of the episode
            # save_rollout_video(
            #     replay_images, total_episodes, success=done, task_description=task_description, log_file=log_file
            # )

            # Log current results
            print(f"Success: {done}")
            print(f"# episodes completed so far: {total_episodes}")
            print(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)")
            log_file.write(f"Success: {done}\n")
            log_file.write(f"# episodes completed so far: {total_episodes}\n")
            log_file.write(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)\n")
            log_file.flush()

        # Log final results
        print(f"Current task success rate: {float(task_successes) / float(task_episodes)}")
        print(f"Current total success rate: {float(total_successes) / float(total_episodes)}")
        log_file.write(f"Current task success rate: {float(task_successes) / float(task_episodes)}\n")
        log_file.write(f"Current total success rate: {float(total_successes) / float(total_episodes)}\n")
        log_file.flush()
        if cfg.use_wandb:
            wandb.log(
                {
                    f"success_rate/{task_description}": float(task_successes) / float(task_episodes),
                    f"num_episodes/{task_description}": task_episodes,
                }
            )

    # Save local log file
    log_file.close()

    # Push total metrics and local log file to wandb
    if cfg.use_wandb:
        wandb.log(
            {
                "success_rate/total": float(total_successes) / float(total_episodes),
                "num_episodes/total": total_episodes,
            }
        )
        wandb.save(local_log_filepath)


if __name__ == "__main__":
    eval_libero()
