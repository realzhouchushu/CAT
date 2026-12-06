#!/usr/bin/env python3
"""Run a CAT encoder pretraining or classification fine-tuning recipe."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

import yaml


HERE = Path(__file__).resolve().parent
REPO = HERE.parent
USER_DIR = REPO / "examples" / "cat"
ADD_OVERRIDES = {
    "criterion.can_sum", "task.load_source_file", "task.load_mel_file",
    "model.add_conv", "model.add_bottleneck", "model.bottleneck_dim",
    "model.clap_loss_type", "model.clap_loss_layer", "model.clap_pooling",
    "model.linear_classifier", "model.linear_layer",
    "model.modalities.image.conv_option", "model.modalities.image.patch_size",
    "model.dispersive_loss", "model.dispersive_loss_layer",
}


def absolute(value):
    return Path(value).expanduser().resolve()


def main():
    recipes = yaml.safe_load((HERE / "encoder.yaml").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=tuple(recipes))
    parser.add_argument("recipe", help="Recipe ID in recipes/encoder.yaml")
    parser.add_argument("--data", required=True, type=absolute, help="Fairseq manifest directory")
    parser.add_argument("--output", required=True, type=absolute)
    parser.add_argument("--checkpoint", type=absolute, help="Encoder pretraining checkpoint for fine-tuning")
    parser.add_argument("--resume", type=absolute, help="Full Fairseq checkpoint for resuming this run")
    parser.add_argument("--weights-file", type=absolute, help="Sample weights CSV for AS-2M fine-tuning")
    parser.add_argument("--gpus", type=int)
    parser.add_argument("--batch-size", type=int, help="Per-GPU batch size")
    parser.add_argument("--update-freq", type=int, help="Gradient accumulation steps")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--override", action="append", default=[], help="Additional Hydra override")
    parser.add_argument("--dry-run", action="store_true", help="Print the Hydra command")
    args = parser.parse_args()
    stage = recipes[args.stage]
    if args.recipe not in stage["variants"]:
        parser.error(f"Unknown {args.stage} recipe; choose from {', '.join(stage['variants'])}")
    if args.stage == "finetune" and not args.checkpoint:
        parser.error("--checkpoint is required for encoder fine-tuning")
    if args.stage == "finetune" and args.recipe == "as2m" and not args.weights_file:
        parser.error("--weights-file is required for AS-2M fine-tuning")
    for key in ("gpus", "batch_size", "update_freq"):
        if getattr(args, key) is not None and getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")

    variant = stage["variants"][args.recipe]
    opts = stage["common"] | variant["overrides"]
    opts.update({
        "common.user_dir": str(USER_DIR),
        "task.data": str(args.data),
        "checkpoint.save_dir": str(args.output),
        "checkpoint.restore_file": str(args.resume or args.output / "checkpoint_last.pt"),
        "hydra.run.dir": str(args.output / "hydra"),
    })
    for option, value in (
        ("distributed_training.distributed_world_size", args.gpus),
        ("dataset.batch_size", args.batch_size),
        ("optimization.update_freq", [args.update_freq] if args.update_freq else None),
        ("common.seed", args.seed),
        ("model.model_path", str(args.checkpoint) if args.checkpoint else None),
        ("task.weights_file", str(args.weights_file) if args.weights_file else None),
    ):
        if value is not None:
            opts[option] = value

    config_name = "pretraining_AS2M" if args.stage == "pretrain" else "finetuning"
    config_dir = USER_DIR / "config"

    def argument(key, value):
        prefix = "+" if key in ADD_OVERRIDES else ""
        return prefix + key + "=" + json.dumps(value, separators=(",", ":"))

    command = [
        sys.executable, str(REPO / "fairseq_cli/hydra_train.py"),
        "--config-dir", str(config_dir), "--config-name", config_name,
        *(argument(key, value) for key, value in opts.items()), *args.override,
    ]
    if args.dry_run:
        print(shlex.join(command))
        return
    for path in (args.data, args.checkpoint, args.resume, args.weights_file):
        if path is not None and not path.exists():
            parser.error(f"Missing input: {path}")
    if args.output.exists() and not args.resume:
        parser.error("Choose a fresh --output or supply --resume")
    subprocess.run(command, cwd=REPO, check=True)


if __name__ == "__main__":
    main()
