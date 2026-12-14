"""How much each unit changed in a run that trained them all: stage 2 (PLAN.md section 4), or with the interface
frozen (section 13).

    python -m envfam.change --run base/F

For each of the 36 units (DiT blocks and trainable LLM layers):

    change(unit) = || f_after(x) - f_before(x) || / || f_before(x) ||

over the run's held-out frames (RECIPE.change_frames frames of the task's held-out demos, fixed noise and
diffusion timesteps), where f is the unit with its weights before (the run's start) or after the run,
and x is what the unit receives in the model BEFORE the run. Feeding both versions the same x measures
the unit's own change, not the changes of the units below it. Norms are over all tokens of the unit's
output. Both versions run under the same bf16 autocast as training, so an unchanged unit gives exactly 0.

Also recorded, for reference: each unit's relative weight change ||W_after - W_before|| / ||W_before||
(AdamW moves every trainable weight at a similar rate, so this is a poor measure of need) and the same for
the interface (the trained parameters outside the units).
"""

import argparse
import copy
from functools import partial

from safetensors.torch import load_file
import torch
from torch.utils._pytree import tree_map

from envfam.config import RECIPE
from envfam.data import fixed_batches, load_demos, split
from envfam.model import build_processor, gr00t_config, load_run_model, modality_configs
from envfam.runs import Run
from envfam.train import autocast, device_of
from envfam.units import prefixes, unit_of, units

# Keyword arguments of an LLM layer that carry a KV cache: a replay must not append to it.
_CACHE_KWARGS = ("past_key_value", "past_key_values")


def _detached_copy(value):
    return tree_map(lambda t: t.detach().clone() if isinstance(t, torch.Tensor) else t, value)


def _hidden(output) -> torch.Tensor:
    """The hidden states a unit returns (LLM layers return a tuple whose first element they are)."""
    return output[0] if isinstance(output, (tuple, list)) else output


def _twin(module: torch.nn.Module, prefix: str, after: dict[str, torch.Tensor]) -> torch.nn.Module:
    """A copy of the unit with the run's final weights (every unit parameter must be in `after`)."""
    twin = copy.deepcopy(module)
    params = dict(twin.named_parameters())
    missing = sorted(prefix + n for n in params if prefix + n not in after)
    if missing:
        raise ValueError(f"the run's weights lack unit parameters {missing[:3]}...: not a default-scope run")
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(after[prefix + name].to(device=p.device, dtype=p.dtype))
    return twin


@torch.no_grad()
def unit_changes(model, after: dict[str, torch.Tensor], batches: list[dict]) -> dict[str, dict]:
    """{unit: {"change", "weight_change"}} of the weights `after` relative to the model's current weights."""
    model.eval()
    device = device_of(model)
    table = units(model)
    twins = {u: _twin(module, prefix, after) for u, (module, prefix) in table.items()}
    sq = {u: [0.0, 0.0] for u in table}  # [sum ||after - before||^2, sum ||before||^2]

    for inputs in batches:
        calls = {}

        def keep(name, _module, args, kwargs):
            calls[name] = (_detached_copy(args), _detached_copy(kwargs))

        handles = [module.register_forward_pre_hook(partial(keep, u), with_kwargs=True)
                   for u, (module, _) in table.items()]
        try:
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                torch.manual_seed(0)  # the same noise and diffusion timesteps for every run
                with autocast(device):
                    model(inputs)
        finally:
            for h in handles:
                h.remove()
        missing = sorted(set(table) - set(calls))
        if missing:
            raise RuntimeError(f"units not called in the forward pass: {missing}")
        for u, (module, _) in table.items():
            args, kwargs = calls.pop(u)
            kwargs = {k: (None if k in _CACHE_KWARGS else v) for k, v in kwargs.items()}
            if "use_cache" in kwargs:
                kwargs["use_cache"] = False
            with autocast(device):
                before = _hidden(module(*args, **kwargs)).float()
                changed = _hidden(twins[u](*args, **kwargs)).float()
            sq[u][0] += (changed - before).square().sum().item()
            sq[u][1] += before.square().sum().item()

    out = {}
    for u, (module, prefix) in table.items():
        w_diff = w_norm = 0.0
        for name, p in module.named_parameters():
            w = p.detach().float()
            w_diff += (after[prefix + name].to(w.device).float() - w).square().sum().item()
            w_norm += w.square().sum().item()
        out[u] = {"change": (sq[u][0] / sq[u][1]) ** 0.5 if sq[u][1] > 0 else 0.0,
                  "weight_change": (w_diff / w_norm) ** 0.5 if w_norm > 0 else 0.0}
    return out


@torch.no_grad()
def interface_weight_change(model, after: dict[str, torch.Tensor]) -> float:
    """Relative weight change of the trained parameters outside the units."""
    table = prefixes(model)
    params = dict(model.named_parameters())
    diff = norm = 0.0
    for name, value in after.items():
        if unit_of(name, table) is None:
            w = params[name].detach().float()
            diff += (value.to(w.device).float() - w).square().sum().item()
            norm += w.square().sum().item()
    return (diff / norm) ** 0.5 if norm > 0 else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="e.g. base/F or libero/F/frozen/all")
    args = parser.parse_args()
    run = Run(args.run)
    if not run.has_change_profile:
        raise ValueError(f"{run} did not learn one task with every unit (start/task or start/task/frozen/all)")
    if run.change_path.exists():
        print(f"{run.change_path} exists")
        return
    if not run.done:
        raise RuntimeError(f"{run} is not trained yet")

    config = gr00t_config()
    processor = build_processor(config)
    mcfg = modality_configs(config)
    before_files = run.start_run.weight_files() if run.start_run else []
    model = load_run_model(config, before_files)  # the run's start: the "before" weights
    _, held = split(load_demos(mcfg, run.tasks)[run.task], RECIPE.held_out_demos)
    batches = fixed_batches(held, RECIPE.change_frames, processor, mcfg, size=RECIPE.change_batch)
    after = load_file(str(run.weights_path()), device=str(device_of(model)))

    result = {
        "run": run.name, "before": [str(p) for p in before_files], "after": str(run.weights_path()),
        "frames": RECIPE.change_frames, "held_out": repr(held), "tokens": "all tokens of each unit's output",
        "interface_weight_change": interface_weight_change(model, after),
        "units": unit_changes(model, after, batches),
    }
    run.write_json("change.json", result)
    top = sorted(result["units"], key=lambda u: -result["units"][u]["change"])[:8]
    print(f"{run}: top units " + ", ".join(f"{u} {result['units'][u]['change']:.3f}" for u in top))


if __name__ == "__main__":
    main()
