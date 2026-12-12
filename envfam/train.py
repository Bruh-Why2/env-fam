"""The training loop: AdamW with linear warmup and cosine decay (fresh for every run), bf16 autocast over
fp32 trainable weights, gradient clipping. Copied from vla-unlearning's vlu/train.py without the
unlearning methods.

Resumable: every RECIPE.save_every(steps) steps it writes resume.pt (weights, optimizer, scheduler, RNG
states, step); a rerun of the same run continues from there with the same batches.
"""

import contextlib
import json
import math
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from envfam.config import RECIPE, data_workers
from envfam.model import check_finite, save_weights
from envfam.units import trainable_named_parameters


def autocast(device: torch.device):
    """bf16 autocast on CUDA, as GR00T's fine-tune; nothing on CPU (the tests)."""
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def device_of(model) -> torch.device:
    return next(model.parameters()).device


def gpu_memory(device) -> dict:
    """GB: this process's peak allocated and reserved memory, and what every process on the device uses now
    (two trainings and a rollout server share the card: only the last shows whether they fit)."""
    free, total = torch.cuda.mem_get_info(device)
    return {"peak_mem_gb": torch.cuda.max_memory_allocated(device) / 2**30,
            "peak_reserved_gb": torch.cuda.max_memory_reserved(device) / 2**30,
            "device_used_gb": (total - free) / 2**30, "device_total_gb": total / 2**30}


def fm_loss(model, inputs: dict) -> torch.Tensor:
    """GR00T's flow-matching loss on one batch."""
    return model(inputs)["loss"]


def jsonl_logger(path, keep_through: int = -1):
    """log(record): append a record (plus a timestamp) to a JSON-lines file and print it. Records of steps
    after `keep_through` left by an interrupted attempt are dropped first, so each step is logged once."""

    def keep(line: str) -> bool:
        try:
            return json.loads(line)["step"] <= keep_through
        except (ValueError, KeyError):
            return False

    if path.exists():
        kept = [line for line in path.read_text().splitlines() if keep(line)]
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text("".join(line + "\n" for line in kept))
        tmp.replace(path)

    def log(record: dict):
        record["time"] = time.time()
        with open(path, "a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    return log


@torch.no_grad()
def probe_losses(model, probes: dict[str, dict]) -> dict[str, float]:
    """Flow-matching loss of each fixed probe batch, with fixed noise and no dropout: comparable across
    steps and runs."""
    was_training = model.training
    model.eval()
    device = device_of(model)
    out = {}
    for name, inputs in probes.items():
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(0)
            with autocast(device):
                out[name] = fm_loss(model, inputs).item()
    model.train(was_training)
    return out


def _optimizer(params: dict[str, torch.nn.Parameter]):
    # No weight decay on biases and norm weights (1-D tensors), like the HF Trainer.
    groups = [
        {"params": [p for p in params.values() if p.ndim >= 2], "weight_decay": RECIPE.weight_decay},
        {"params": [p for p in params.values() if p.ndim < 2], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=RECIPE.lr)


def _rng_state(device) -> dict:
    state = {"cpu": torch.get_rng_state(), "python": random.getstate(), "numpy": np.random.get_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def _set_rng_state(state: dict, device) -> None:
    torch.set_rng_state(state["cpu"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def train(run_dir, model, batches, steps: int, probes: dict[str, dict], save_at=(), num_workers: int | None = None,
          weights_extra: dict | None = None, stop_after: int | None = None):
    """Train the model's trainable parameters for `steps` steps on `batches` (a Dataset of whole batches).
    Writes snapshots step_NNNNNN.safetensors at `save_at` and weights.safetensors at the end.
    stop_after: return after that many steps without finishing (tests of the resume path)."""
    device = device_of(model)
    named = trainable_named_parameters(model)
    params = list(named.values())
    optimizer = _optimizer(named)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _cosine(steps))
    save_every = RECIPE.save_every(steps)
    resume_path = run_dir / "resume.pt"

    start = 0
    if resume_path.exists():
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        if state["steps"] != steps or set(state["weights"]) != set(named) or not 0 < state["step"] < steps:
            raise ValueError(f"{resume_path} belongs to another training (steps or trainable parameters differ); "
                             "delete it to start over")
        check_finite(state["weights"], "resume weights")
        with torch.no_grad():
            for name, p in named.items():
                p.copy_(state["weights"][name])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        _set_rng_state(state["rng"], device)
        start = state["step"]
        print(f"resuming at step {start}", flush=True)

    workers = data_workers() if num_workers is None else num_workers
    loader_kwargs = dict(prefetch_factor=4, pin_memory=True, multiprocessing_context="fork") if workers else {}
    loader = DataLoader(batches, batch_size=None, sampler=range(start, steps), num_workers=workers,
                        generator=torch.Generator().manual_seed(0), **loader_kwargs)
    log = jsonl_logger(run_dir / "train_log.jsonl", keep_through=start if start > 0 else -1)
    if start == 0:
        log({"step": 0, "probe": probe_losses(model, probes)})
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    window = {"start": time.time(), "steps": 0, "loss": 0.0, "grad_norm": 0.0, "wait": 0.0}
    asked = time.monotonic()  # when the loop last asked for a batch
    for step, batch in zip(range(start, steps), loader):
        window["wait"] += time.monotonic() - asked
        with autocast(device):
            loss = fm_loss(model, batch)
        check_finite({"loss": loss}, f"training step {step + 1}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, RECIPE.max_grad_norm, error_if_nonfinite=True).item()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        done = step + 1
        window["steps"] += 1
        window["loss"] += loss.item()
        window["grad_norm"] += grad_norm
        if done % RECIPE.log_every == 0 or done == steps:
            check_finite(named, f"weights at step {done}")
            elapsed = time.time() - window["start"]
            record = {"step": done, "lr": scheduler.get_last_lr()[0], "loss": window["loss"] / window["steps"],
                      "grad_norm": window["grad_norm"] / window["steps"], "steps_per_s": window["steps"] / elapsed,
                      "data_wait_frac": window["wait"] / elapsed}
            if device.type == "cuda":
                record.update(gpu_memory(device))
            if done % RECIPE.probe_every == 0 or done == steps:
                record["probe"] = probe_losses(model, probes)
            log(record)
            window = {"start": time.time(), "steps": 0, "loss": 0.0, "grad_norm": 0.0, "wait": 0.0}

        if done in save_at:
            save_weights(model, run_dir / f"step_{done:06d}.safetensors", weights_extra)
        if done % save_every == 0 and done < steps:
            check_finite(named, f"weights at step {done}")
            state = {"step": done, "steps": steps,
                     # On the device: torch.save copies one tensor at a time to the CPU, as for the
                     # optimizer state (a .cpu() copy of all weights cost GBs of RAM).
                     "weights": {n: p.detach() for n, p in named.items()},
                     "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                     "rng": _rng_state(device)}
            tmp = resume_path.with_name("resume.pt.tmp")
            torch.save(state, tmp)
            tmp.replace(resume_path)  # atomic: a crash leaves the old or the new state
        if stop_after is not None and done >= stop_after:
            return
        asked = time.monotonic()

    save_weights(model, run_dir / "weights.safetensors", weights_extra)
    resume_path.unlink(missing_ok=True)


def _cosine(steps: int):
    """Linear warmup over warmup_ratio of the steps, then cosine decay to 0 (transformers'
    get_cosine_schedule_with_warmup, written out so the tests need no transformers)."""
    warmup = math.ceil(RECIPE.warmup_ratio * steps)

    def factor(step: int) -> float:
        if step < warmup:
            return step / max(1, warmup)
        progress = (step - warmup) / max(1, steps - warmup)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return factor
