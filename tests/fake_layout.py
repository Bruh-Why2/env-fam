"""The fake model's unit layout (tests/fakes.py), without torch, for tests/fake_item.py."""

N_BLOCKS, N_LLM, N_TOP = 8, 4, 2  # DiT blocks, LLM layers, trainable top LLM layers


def default_units() -> list[str]:
    from envfam.config import DIT_KIND

    return ([f"dit.block{i:02d}.{DIT_KIND[i % 4]}" for i in range(N_BLOCKS)]
            + [f"vlm.layer{i:02d}" for i in range(N_LLM - N_TOP, N_LLM)])
