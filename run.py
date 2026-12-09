#!/usr/bin/env python3
"""Repository-level workflow dispatcher."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TRAINING_ROOT = ROOT / "code/training_and_evaluation"
DIFFUSION_ROOT = TRAINING_ROOT / "diffusion_policy_nc"
FIGURE6_SCRIPT = ROOT / "code/figures/figure6_nc_regularization/plot.py"

WORKFLOWS = (
    ("OpenPI", "code/training_and_evaluation/openpi", "VLA training, evaluation, and analysis"),
    ("OpenVLA", "code/training_and_evaluation/openvla", "VLA training, evaluation, and analysis"),
    ("BAKU", "code/training_and_evaluation/baku", "Multitask policy training and analysis"),
    ("VQ-BeT", "code/training_and_evaluation/vqbet", "Action-token policy training and analysis"),
    ("Diffusion policy + NC", "code/training_and_evaluation/diffusion_policy_nc", "LIBERO-GOAL and ManiSkill release"),
)


def run(command: list[str], cwd: Path | None = None) -> int:
    print("+", " ".join(command))
    return subprocess.call(command, cwd=cwd or ROOT)


def list_workflows() -> int:
    print("Available workflows\n")
    for name, path, purpose in WORKFLOWS:
        print(f"{name:24} {path:62} {purpose}")
    print("\nUse `python run.py --help` for runnable repository-level commands.")
    return 0


def check_release() -> int:
    required = [
        ROOT / "README.md",
        DIFFUSION_ROOT / "README.md",
        DIFFUSION_ROOT / "train.py",
        DIFFUSION_ROOT / "nc_dp/action_groups.py",
        DIFFUSION_ROOT / "nc_dp/nc_regularization.py",
        DIFFUSION_ROOT / "configs/libero_goal.yaml",
        DIFFUSION_ROOT / "configs/maniskill/push_cube.yaml",
    ]
    required.extend(ROOT / path for _, path, _ in WORKFLOWS)
    missing = [path.relative_to(ROOT) for path in required if not path.exists()]
    if missing:
        print("Release check failed. Missing:", file=sys.stderr)
        for path in missing:
            print(f"  - {path}", file=sys.stderr)
        return 1
    print("Release check passed: model workflows and diffusion-policy release are present.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="List, validate, and run the repository's reproducible workflows."
    )
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("list", help="show the model workflow map")
    subparsers.add_parser("check", help="validate the release structure")
    subparsers.add_parser("test-diffusion", help="run NC diffusion-policy unit tests")

    figure = subparsers.add_parser("figure6", help="regenerate Figure 6 panels b-d")
    figure.add_argument("--output-dir", type=Path)

    train = subparsers.add_parser("train-diffusion", help="invoke the diffusion-policy trainer")
    train.add_argument("args", nargs=argparse.REMAINDER, help="arguments forwarded to train.py")
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("No command supplied; running the lightweight release check.\n")
        return check_release()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "list":
        return list_workflows()
    if args.command == "check":
        return check_release()
    if args.command == "test-diffusion":
        return run([sys.executable, "-m", "pytest"], cwd=DIFFUSION_ROOT)
    if args.command == "figure6":
        command = [sys.executable, str(FIGURE6_SCRIPT)]
        if args.output_dir is not None:
            command.extend(("--output-dir", str(args.output_dir)))
        return run(command)
    if args.command == "train-diffusion":
        forwarded = args.args[1:] if args.args[:1] == ["--"] else args.args
        if not forwarded:
            parser.error("train-diffusion requires arguments for train.py; see the diffusion README")
        return run([sys.executable, "train.py", *forwarded], cwd=DIFFUSION_ROOT)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
