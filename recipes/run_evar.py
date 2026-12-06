#!/usr/bin/env python3
"""Evaluate a frozen CAT encoder with an installed EVAR checkout."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TASKS = ("esc50", "us8k", "spcv2", "vc1", "voxforge", "cremad", "gtzan", "nsynth", "surge")
BOOTSTRAP = """
import importlib.util
import runpy
import sys
import evar

adapter = sys.argv.pop(1)
spec = importlib.util.spec_from_file_location("evar.ar_cat", adapter)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
evar.ar_cat = module
runpy.run_path("lineareval.py", run_name="__main__")
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evar", required=True, type=Path, help="EVAR checkout with datasets prepared")
    parser.add_argument("--checkpoint", required=True, type=Path, help="CAT encoder pretraining checkpoint")
    parser.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    parser.add_argument("--seeds", nargs="+", type=int, default=range(42, 48))
    args = parser.parse_args()
    evar = args.evar.expanduser().resolve()
    checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    if not (evar / "lineareval.py").is_file():
        parser.error(f"Missing EVAR entrypoint in {evar}")
    adapter = HERE / "evar" / "ar_cat.py"
    config = HERE / "evar" / "cat.yaml"
    user_module = REPO / "examples" / "cat"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(evar), str(REPO), env.get("PYTHONPATH"))))
    for task in args.tasks:
        command = [
            sys.executable, "-c", BOOTSTRAP, str(adapter), str(config), task,
            f"--options=weight_file={checkpoint},model_dir={user_module}",
        ]
        subprocess.run([*command, "--seed=42", "--step=2pass_1_precompute_only"], cwd=evar, env=env, check=True)
        for seed in args.seeds:
            subprocess.run([*command, f"--seed={seed}", "--step=2pass_2_train_test"], cwd=evar, env=env, check=True)


if __name__ == "__main__":
    main()
