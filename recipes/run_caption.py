#!/usr/bin/env python3
"""Run a recorded SLAM-AAC caption recipe with local data and weights."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import yaml


HERE = Path(__file__).resolve().parent
REPO = HERE.parent
CAPTION = REPO / "examples" / "cat" / "audio_caption"
SLAM_AAC = CAPTION / "examples" / "slam_aac"


def overlay(base, overrides):
    return {
        key: overlay(base[key], value)
        if isinstance(value, dict) and isinstance(base.get(key), dict)
        else value
        for key, value in (base | overrides).items()
    }


def launch(program, arguments, env):
    subprocess.run([sys.executable, str(program), *map(str, arguments)],
                   cwd=CAPTION, env=env, check=True)


def hydra(program, configuration, env):
    with tempfile.TemporaryDirectory(prefix="cat-caption-") as directory:
        config = Path(directory) / "run.yaml"
        config.write_text(yaml.safe_dump(configuration, sort_keys=False))
        launch(SLAM_AAC / program, ["--config-path", directory, "--config-name", "run"], env)


def build_config(args, recipes, output, checkpoint):
    stage = "eval" if args.stage == "watch" else args.stage
    recipe = recipes[stage]
    configuration = deepcopy(overlay(recipe["common"], recipe["variants"][args.model]))
    configuration["hydra"] = {"run": {"dir": str(output)}, "job": {"chdir": False}}
    model = configuration["model_config"]
    model.update(llm_path=args.llm, encoder_path=str(args.encoder),
                 encoder_fairseq_dir=str(args.encoder_user_dir))
    dataset = configuration["dataset_config"]
    dataset["val_data_path"] = str(args.inference if stage == "eval" else args.validation)
    if stage != "eval":
        dataset["train_data_path"] = str(args.train)
    train = configuration["train_config"]
    train["output_dir"] = str(output)
    if stage != "eval" and args.epochs is not None:
        train["num_epochs"] = args.epochs
    configuration["log_config"] = {
        "use_wandb": False, "log_file": str(output / "train.log"),
        "wandb_dir": str(output), "wandb_exp_name": output.name,
    }
    if checkpoint:
        configuration["ckpt_path"] = str(checkpoint)
    if args.peft_checkpoint:
        configuration["peft_ckpt"] = str(args.peft_checkpoint)
    return configuration


def evaluate(args, recipes, checkpoint, output, env):
    if (output / "metrics.json").is_file():
        record = json.loads((output / "evaluation_input.json").read_text())
        if record != {"checkpoint": str(checkpoint), "model": args.model}:
            raise ValueError(f"Evaluation output belongs to another checkpoint: {output}")
        return
    output.mkdir(parents=True, exist_ok=False)
    (output / "evaluation_input.json").write_text(
        json.dumps({"checkpoint": str(checkpoint), "model": args.model}, indent=2) + "\n"
    )
    cfg = build_config(args, recipes, output, checkpoint)
    for beam in range(2, 9):
        cfg["model_config"]["num_beams"] = beam
        cfg["decode_log"] = str(output / f"decode_beam{beam}")
        hydra("inference_aac_batch.py", cfg, env)
    launch(SLAM_AAC / "utils/clap_refine.py", [
        "--start_beam", 2, "--end_beam", 8, "--clap_ckpt", args.refine_checkpoint,
        "--config", args.refine_config, "--test_jsonl", args.inference, "--exp_explorer", output,
    ], env)
    pending = output / "metrics.pending.json"
    launch(SLAM_AAC / "scripts/score_clotho_5ref.py", [
        "--refs", args.references, "--pred", output / "decode_beam2-8_pred", "--json", pending,
    ], env)
    scores = json.loads(pending.read_text())
    if scores["n_matched"] != 1045 or scores["n_audio"] != 1045:
        raise RuntimeError("Clotho scoring did not cover all 1,045 evaluation clips")
    pending.replace(output / "metrics.json")


def execute(args, recipes, env):
    if args.stage in ("pretrain", "sft"):
        cfg = build_config(args, recipes, args.output, args.checkpoint)
        if args.output.exists():
            raise ValueError(f"Choose a fresh output directory: {args.output}")
        hydra("finetune_aac.py", cfg, env)
    elif args.stage == "eval":
        evaluate(args, recipes, args.checkpoint, args.output, env)
    else:
        for epoch in range(1, (args.epochs or 10) + 1):
            handoff = args.sft_run / f"epoch-{epoch:02d}.json"
            while not handoff.is_file():
                time.sleep(20)
            manifest = json.loads(handoff.read_text())
            if manifest["epoch"] != epoch:
                raise ValueError(f"Unexpected epoch in {handoff}")
            checkpoint = Path(manifest["checkpoint"]).resolve(strict=True)
            evaluate(args, recipes, checkpoint, args.output / f"epoch-{epoch:02d}", env)


def main():
    recipes = yaml.safe_load((HERE / "caption.yaml").read_text())["stages"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pretrain", "sft", "eval", "watch"))
    parser.add_argument("model", choices=tuple(recipes["sft"]["variants"]))
    parser.add_argument("--llm", required=True, help="Vicuna checkout or Hugging Face model ID")
    for name in ("encoder", "output", "train", "validation", "inference", "references", "checkpoint",
                 "peft-checkpoint", "refine-checkpoint", "refine-config", "sft-run"):
        parser.add_argument("--" + name, type=lambda x: Path(x).expanduser().resolve(),
                            required=name in ("encoder", "output"))
    parser.add_argument("--encoder-user-dir", type=Path, default=CAPTION / "encoder_user_dir")
    parser.add_argument("--epochs", type=int, help="Override recipe epochs or number of epochs to watch")
    parser.add_argument("--max-updates", type=int, help="Stop fresh Caption pretraining at this optimizer update")
    parser.add_argument("--warm-start-step", type=int, help="Offset for a weights-only pretraining restart")
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved Hydra configuration")
    args = parser.parse_args()
    args.encoder_user_dir = args.encoder_user_dir.expanduser().resolve()
    if Path(args.llm).expanduser().exists():
        args.llm = str(Path(args.llm).expanduser().resolve())

    required = ["train", "validation"] if args.stage in ("pretrain", "sft") else [
        "inference", "references", "refine_checkpoint", "refine_config",
    ]
    if args.stage in ("sft", "eval") or args.warm_start_step:
        required.append("checkpoint")
    if args.stage == "watch":
        required.append("sft_run")
    for arg in required:
        if getattr(args, arg) is None:
            parser.error("--" + arg.replace("_", "-") + " is required for " + args.stage)
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.max_updates is not None and (args.stage != "pretrain" or args.warm_start_step or args.max_updates < 1):
        parser.error("--max-updates requires fresh pretraining and a positive count")
    if args.warm_start_step is not None and (args.stage != "pretrain" or args.warm_start_step < 1):
        parser.error("--warm-start-step is only valid for pretraining and must be positive")
    if args.dry_run:
        print(yaml.safe_dump(build_config(args, recipes, args.output, args.checkpoint), sort_keys=False))
        return

    for arg in ("encoder", *required):
        if not getattr(args, arg).exists() and arg != "sft_run":
            parser.error(f"Missing {arg}: {getattr(args, arg)}")
    env = os.environ.copy()
    env.update(
        PYTHONPATH=os.pathsep.join(filter(None, (str(CAPTION / "src"), str(REPO), env.get("PYTHONPATH")))),
        AAC_MAX_UPDATES=str(args.max_updates or 0),
        AAC_WARM_START_STEP=str(args.warm_start_step or 0),
        AAC_SAVE_ALL_CHECKPOINTS=str(int(args.stage == "pretrain")),
        AAC_EPOCH_CHECKPOINTS=str(int(args.stage == "sft")),
        AAC_USE_BF16=str(int(args.model == "m2d")),
        AAC_FAIL_ON_NONFINITE=str(int(args.model in ("beats", "m2d"))),
        PROBE_MAX_STEPS="0",
    )
    execute(args, recipes, env)


if __name__ == "__main__":
    main()
