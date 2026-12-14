"""Train one run of the pilot (envfam/runs.py names them).

    python -m envfam.train_run --run libero/F/top2

Safe to rerun: a finished run is skipped, an interrupted one resumes from resume.pt. Its start
(LIBERO-GR00T) and, for top/swap runs, the change profile that picks its units must exist first
(envfam/worker.py takes care of the order).
"""

import argparse
import os
import subprocess

import torch

from envfam.config import CHECK, PROJECT_DIR, RECIPE, SCALE
from envfam.data import Batches, fixed_batch, load_demos, split
from envfam.model import build_processor, gr00t_config, load_run_model, modality_configs
from envfam.runs import Run
from envfam.train import train
from envfam.units import apply_scope, choose_units, describe, trainable_named_parameters, units


def git_commit() -> str:
    try:
        head = subprocess.run(["git", "-C", str(PROJECT_DIR), "rev-parse", "HEAD"], capture_output=True, text=True)
        dirty = subprocess.run(["git", "-C", str(PROJECT_DIR), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True)
        return head.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except OSError:
        return "unknown"


def training_demos(run: Run, mcfg) -> tuple[dict, dict]:
    """(training demos, probe demos) of a run, by name. Training: all demos of LIBERO-GR00T's tasks; a check
    task's demos minus its held-out ones. Probes: a check task's held-out demos; a familiar task's demos."""
    demos = load_demos(mcfg, run.tasks)
    train_demos, probe_demos = {}, {}
    for letter, d in demos.items():
        if letter in CHECK:
            train_demos[letter], probe_demos[f"{letter}:held-out"] = split(d, RECIPE.held_out_demos)
        else:
            train_demos[letter] = probe_demos[letter] = d
    return train_demos, probe_demos


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()

    run = Run(args.run)
    if run.done:
        print(f"{run} is already done")
        return
    if run.start_run and not run.start_run.done:
        raise RuntimeError(f"{run} starts from {run.start_run}, which is not trained yet")

    torch.manual_seed(RECIPE.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    config = gr00t_config()
    processor = build_processor(config)
    mcfg = modality_configs(config)
    model = load_run_model(config, run.start_run.weight_files() if run.start_run else [])
    all_units = list(units(model))
    chosen = choose_units(run, all_units)
    apply_scope(model, chosen, interface=not run.interface_frozen)
    trainable = sorted(trainable_named_parameters(model))

    train_demos, probe_demos = training_demos(run, mcfg)
    probes = {name: fixed_batch(d, RECIPE.probe_frames, processor, mcfg) for name, d in probe_demos.items()}
    batches = Batches(train_demos, processor, mcfg, RECIPE.batch_size, run.steps)

    info = {
        "run": run.name, "stage": run.stage, "start": run.start, "tasks": list(run.tasks),
        "budget": list(run.budget) if run.budget else None,
        "ranking_run": run.ranking_run.name if run.ranking_run else None,
        "units": chosen if chosen is not None else all_units, "all_units": all_units,
        "interface": "frozen" if run.interface_frozen else "trained",
        "steps": run.steps, "save_at": list(run.save_at), "batch_seed": batches.seed,
        "demos": {k: repr(v) for k, v in {**train_demos, **probe_demos}.items()},
        "model": describe(model), "trainable_tensors": len(trainable), "recipe": RECIPE.__dict__,
        "scale": SCALE, "git": git_commit(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
    }
    print(f"{run}: units {info['units']}; interface {info['interface']}; {info['model']}", flush=True)
    resume = (run.dir / "resume.pt").exists()
    if resume and run.read_json("run.json").get("units") != info["units"]:
        raise RuntimeError(f"{run}: resume.pt was trained on other units than chosen now; delete {run.dir} to restart")
    run.write_json("run.json", info)
    train(run.dir, model, batches, run.steps, probes, save_at=run.save_at,
          weights_extra={"run": run.name, "units": info["units"]})
    print(f"{run} done: {run.weights_path()}")


if __name__ == "__main__":
    main()
