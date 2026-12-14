"""The 36 units (PLAN.md section 1): what they are, how a scope restricts training to some of them, and which
ones a stage-3 run trains.

Units, in model order: GR00T's 32 DiT blocks, named dit.blockNN.<kind> (kind x-text / self / x-image: block i
is of kind DIT_KIND[i % 4]), then the LLM layers its default fine-tune trains, named vlm.layerNN. The names
match vla-unlearning's drift output.

Scopes:
    None (default)  NVIDIA's default trainable scope: projectors, VL layer norm, DiT, top-4 LLM layers
    [units]         the default scope minus the units not listed ([]: no unit). The "interface" (the default scope's
                    parameters outside the units: projectors, VL layer norm, timestep encoder, proj_out)
                    stays trainable, unless it is frozen too (interface=False; the frozen runs of PLAN.md section 13).

Unit choice of a stage-3 run (envfam/runs.py names them): top<k> = the k units that changed most in the
start's own stage-2 run on the task; swap<k> = the other start's top k; rand<k> = k units drawn at random
from a seed fixed per (task, k) and draw (rand<k>, rand<k>b, ...); interface = no unit (PLAN.md section 10).
"""

import numpy as np
import torch

from envfam.config import DIT_BLOCKS, DIT_KIND, RECIPE, VLM_LAYERS


def dit_blocks(model):
    return model.action_head.model.transformer_blocks


def llm_layers(model):
    return model.backbone.model.language_model.model.layers


def units(model) -> dict[str, tuple[torch.nn.Module, str]]:
    """{unit name: (module, parameter-name prefix)} in model order."""
    out = {}
    for i, block in enumerate(dit_blocks(model)):
        out[f"dit.block{i:02d}.{DIT_KIND[i % 4]}"] = (block, f"action_head.model.transformer_blocks.{i}.")
    layers = llm_layers(model)
    # The LLM layers the default scope trains, found on first use (before apply_scope freezes any) and kept on
    # the model, so a restricted scope does not change the list of units.
    if not hasattr(model, "_envfam_llm_units"):
        model._envfam_llm_units = tuple(i for i, layer in enumerate(layers)
                                        if any(p.requires_grad for p in layer.parameters()))
    for i in model._envfam_llm_units:
        out[f"vlm.layer{i:02d}"] = (layers[i], f"backbone.model.language_model.model.layers.{i}.")
    return out


def check_layout(model) -> None:
    """Stop if GR00T's layout is not the one the pilot was planned for (32 DiT blocks, 4 trainable LLM layers)."""
    names = list(units(model))
    n_dit = sum(n.startswith("dit.") for n in names)
    if n_dit != DIT_BLOCKS or len(names) - n_dit != VLM_LAYERS:
        raise RuntimeError(f"expected {DIT_BLOCKS} DiT blocks and {VLM_LAYERS} trainable LLM layers, found {n_dit} "
                           f"and {len(names) - n_dit}: the GR00T version differs from the one PLAN.md assumes")


def unit_of(param_name: str, prefixes: dict[str, str]) -> str | None:
    """The unit a parameter belongs to (prefixes: {unit: prefix}), or None for the interface / frozen parts."""
    return next((unit for unit, prefix in prefixes.items() if param_name.startswith(prefix)), None)


def prefixes(model) -> dict[str, str]:
    return {u: prefix for u, (_, prefix) in units(model).items()}


# --- Scopes ---------------------------------------------------------------------------------------------------


def trainable_named_parameters(model) -> dict[str, torch.nn.Parameter]:
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


def apply_scope(model, chosen: list[str] | None, interface: bool = True) -> None:
    """Restrict the default scope to the `chosen` units (None: all of them) plus the interface (interface=False:
    without it)."""
    table = prefixes(model)
    keep = set(table) if chosen is None else set(chosen)
    unknown = sorted(keep - set(table))
    if unknown:
        raise ValueError(f"unknown units {unknown}")
    if not keep and not interface:
        raise ValueError("nothing would train: no units and no interface")
    for name, p in model.named_parameters():
        unit = unit_of(name, table)
        if not (interface if unit is None else unit in keep):
            p.requires_grad_(False)  # only ever freezes: what the default scope froze stays frozen


def describe(model) -> dict:
    """Parameter counts for logs: total, trainable, and the trainable part outside the units (interface)."""
    table = prefixes(model)
    trainable = trainable_named_parameters(model)
    interface = sum(p.numel() for n, p in trainable.items() if unit_of(n, table) is None)
    return {"total_params": sum(p.numel() for p in model.parameters()),
            "trainable_params": sum(p.numel() for p in trainable.values()), "interface_params": interface}


# --- Unit choice of stage-3 runs ----------------------------------------------------------------------------


def ranking(change: dict) -> list[str]:
    """Units by decreasing change (ties: model order), from a change.json."""
    order = list(change["units"])
    return sorted(order, key=lambda u: (-change["units"][u]["change"], order.index(u)))


def random_units(all_units: list[str], task: str, k: int, draw: int = 0) -> list[str]:
    """k units drawn uniformly without replacement, from a seed fixed per (task, k, draw); in model order."""
    rng = np.random.default_rng([RECIPE.seed, ord(task), k, 7] + ([draw] if draw else []))  # draw 0: the pilot's
    picked = set(rng.choice(len(all_units), k, replace=False).tolist())
    return [u for i, u in enumerate(all_units) if i in picked]


def choose_units(run, all_units: list[str]) -> list[str] | None:
    """The units an envfam.runs.Run trains, in model order (None = the default scope)."""
    if run.budget is None:
        return None
    kind, k = run.budget
    if k > len(all_units):
        raise ValueError(f"{run}: budget {k} exceeds the {len(all_units)} units")
    if kind == "interface":
        return []
    if kind == "rand":
        return random_units(all_units, run.task, k, run.draw)
    source = run.ranking_run
    if not source.change_path.exists():
        raise RuntimeError(f"{run} needs the change profile of {source} ({source.change_path}), which is missing")
    change = source.read_json("change.json")
    if list(change["units"]) != list(all_units):
        raise ValueError(f"{source.change_path} lists other units than this model has")
    top = set(ranking(change)[:k])
    return [u for u in all_units if u in top]
