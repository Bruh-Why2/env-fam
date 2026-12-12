"""GR00T N1.6: building it as NVIDIA's LIBERO fine-tune does, and weight files.

The construction mirrors NVIDIA's single-node fine-tune at the Isaac-GR00T commit pinned in slurm/env.sh
(gr00t/experiment/launch_finetune.py and gr00t/model/gr00t_n1d6/setup.py), copied from vla-unlearning's
vlu/model.py. If the GR00T commit changes, re-check it against those files. The units and trainable scopes
are in envfam/units.py.

A weight file holds only the parameters a run trained, in fp32. A run's model is the base checkpoint,
then its start's file (LIBERO-GR00T's, if it starts there), then its own file.
"""

import json
from pathlib import Path
import struct

from safetensors.torch import load_file
import torch

from envfam.config import BASE_MODEL, EMBODIMENT, GOAL_DATASET, RECIPE
from envfam.units import check_layout, trainable_named_parameters

# Image augmentation of NVIDIA's examples/finetune.sh
COLOR_JITTER = {"brightness": 0.3, "contrast": 0.4, "saturation": 0.5, "hue": 0.08}
HF_KWARGS = {"trust_remote_code": True}


# --- Building GR00T (needs the GR00T environment; imported lazily so the tests run without it) ----------


def _register_gr00t() -> None:
    """Register GR00T's model and processor classes with transformers' AutoModel / AutoProcessor (importing
    gr00t.model does it). Without it, AutoProcessor.from_pretrained(BASE_MODEL) fails with "Unrecognized
    processing class": vla-unlearning imports it at module level, here each builder calls this first."""
    import gr00t.model  # noqa: F401


def gr00t_config():
    """The GR00T Config that launch_finetune.py builds for a LIBERO-Goal fine-tune (default scope)."""
    from gr00t.configs.base_config import get_default_config

    config = get_default_config().load_dict(
        {"data": {"datasets": [{"dataset_paths": [str(GOAL_DATASET)], "mix_ratio": 1.0, "embodiment_tag": EMBODIMENT}]}}
    )
    m = config.model
    m.tune_llm, m.tune_visual, m.tune_projector, m.tune_diffusion_model = False, False, True, True
    m.state_dropout_prob = 0.0
    m.color_jitter_params = COLOR_JITTER
    m.extra_augmentation_config = None
    m.load_bf16, m.reproject_vision, m.eagle_collator = False, False, True
    m.model_name = "nvidia/Eagle-Block2A-2B-v2"
    m.backbone_trainable_params_fp32 = True
    m.use_relative_action = True
    config.validate()  # keeps only the libero_panda modality config and fills action defaults
    return config


def modality_configs(config) -> dict:
    return config.data.modality_configs[EMBODIMENT]


def build_processor(config):
    """GR00T's processor (image transforms, state/action normalization, tokenization), in train mode.

    Normalization statistics are pinned to the full LIBERO-Goal dataset (all ten tasks) for every run:
    GR00T would otherwise recompute them from whatever an op trains on, which would change the action
    scaling from run to run."""
    from transformers import AutoProcessor

    from envfam.data import episode_loader

    _register_gr00t()
    m = config.model
    processor = AutoProcessor.from_pretrained(
        BASE_MODEL,
        modality_configs=config.data.modality_configs,
        image_crop_size=m.image_crop_size,
        image_target_size=m.image_target_size,
        random_rotation_angle=m.random_rotation_angle,
        color_jitter_params=m.color_jitter_params,
        model_name=m.model_name,
        model_type=m.backbone_model_type,
        formalize_language=m.formalize_language,
        apply_sincos_state_encoding=m.apply_sincos_state_encoding,
        max_action_horizon=m.action_horizon,
        use_albumentations=m.use_albumentations_transforms,
        extra_augmentation_config=m.extra_augmentation_config,
        shortest_image_edge=m.shortest_image_edge,
        crop_fraction=m.crop_fraction,
        transformers_loading_kwargs=HF_KWARGS,
        use_alternate_vl_dit=m.use_alternate_vl_dit,
        use_relative_action=m.use_relative_action,
        **HF_KWARGS,
    )
    stats = episode_loader(modality_configs(config)).get_dataset_statistics()  # reads meta/stats.json only
    processor.set_statistics({EMBODIMENT: stats}, override=True)
    processor.train()
    return processor


def load_base(config, device: str = "cuda"):
    """Base GR00T N1.6 with the default trainable scope."""
    from transformers import AutoModel

    _register_gr00t()
    m = config.model
    model, info = AutoModel.from_pretrained(
        BASE_MODEL,
        tune_llm=m.tune_llm,
        tune_visual=m.tune_visual,
        tune_projector=m.tune_projector,
        tune_diffusion_model=m.tune_diffusion_model,
        tune_vlln=m.tune_vlln,
        state_dropout_prob=m.state_dropout_prob,
        backbone_trainable_params_fp32=m.backbone_trainable_params_fp32,
        transformers_loading_kwargs=HF_KWARGS,
        output_loading_info=True,
        **HF_KWARGS,
    )
    # As NVIDIA's setup.py: fill the state-dropout mask token if the checkpoint lacks it. With state dropout 0
    # (our config and the checkpoint's) GR00T creates no mask token, so this does nothing in the pilot; it is
    # kept, from a fixed generator, in case dropout is turned on.
    token = model.action_head.mask_token
    if any("mask_token" in k for k in info.get("missing_keys", [])) and token is not None:
        noise = torch.randn(token.shape, generator=torch.Generator().manual_seed(RECIPE.seed))
        with torch.no_grad():
            token.data.copy_(0.02 * noise.to(token.dtype))
    check_layout(model)
    return model.to(device)


def load_run_model(config, files: list[Path], device: str = "cuda"):
    """The base model with weight files applied in order (envfam.runs.Run.weight_files), default scope."""
    model = load_base(config, device)
    for path in files:
        load_weights(model, path)
    return model


# --- Weight files -----------------------------------------------------------------------------------------


def check_finite(tensors: dict[str, torch.Tensor], context: str) -> None:
    bad = [name for name, t in tensors.items() if not torch.isfinite(t.detach()).all()]
    if bad:
        raise FloatingPointError(f"{context}: non-finite tensors: {', '.join(bad[:5])}")


def save_weights(model, path: Path, extra: dict | None = None) -> None:
    """The trainable parameters, fp32, written atomically (the final file's existence marks a run done).

    A safetensors file (load_file reads it; metadata {"extra": json}), written one tensor at a time: safetensors'
    save_file needs every tensor in CPU memory at once (older versions copy each to bytes on top), so a run's
    end held about twice its trainable weights in extra RAM; in smoke job 22744 that is where LIBERO-GR00T's
    training (all 5 tasks' demos in RAM, beside a rollout) was killed at the job's memory limit."""
    params = sorted(trainable_named_parameters(model).items())
    check_finite(dict(params), f"cannot save {path}")
    header, offset = {"__metadata__": {"extra": json.dumps(extra or {})}}, 0
    for name, p in params:
        size = p.numel() * 4
        header[name] = {"dtype": "F32", "shape": list(p.shape), "data_offsets": [offset, offset + size]}
        offset += size
    head = json.dumps(header, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)  # as safetensors: the data starts 8-byte aligned
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head)
        for _, p in params:
            f.write(p.detach().float().cpu().contiguous().numpy().data)  # little-endian, as the format
    tmp.replace(path)


def load_weights(model, path: Path, expect: set[str] | None = None) -> None:
    """Copy a weight file into the model. Every tensor must name a parameter; with `expect`, the file must
    hold exactly those parameters (a run's own file holds exactly its trainable parameters)."""
    state = load_file(str(path))
    check_finite(state, f"cannot load {path}")
    params = dict(model.named_parameters())
    unknown = sorted(set(state) - set(params))
    if unknown:
        raise ValueError(f"{path} holds tensors the model does not have: {unknown[:5]}")
    if expect is not None and set(state) != expect:
        raise ValueError(f"{path} does not hold exactly the expected parameters (missing "
                         f"{sorted(expect - set(state))[:5]}, extra {sorted(set(state) - expect)[:5]})")
    with torch.no_grad():
        for name, value in state.items():
            params[name].copy_(value.to(params[name].dtype))
