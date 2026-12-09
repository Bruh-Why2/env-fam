"""Shared setup of the CPU tests: a temporary runs directory, and a small fake model and data with GR00T N1.6's
module layout and calling conventions.

Import this module FIRST in a test: envfam.config reads EF_RUNS_DIR when it is imported.
The fake mirrors what envfam relies on: module paths (LLM layers returning tuples and taking a KV-cache
keyword, DiT transformer_blocks called with keywords, projectors, timestep encoder, proj_out), the default
trainable scope (projectors + DiT + top LLM layers; vision and lower LLM layers frozen), and
forward(inputs) -> {"loss"} with random flow-matching noise and timesteps.
"""

import os
from pathlib import Path
import sys
import tempfile

# One temporary directory per test process; subprocesses of a test (tests/fake_item.py) inherit it.
if "ENVFAM_TEST_TMP" not in os.environ:
    os.environ["ENVFAM_TEST_TMP"] = tempfile.mkdtemp(prefix="envfam_tests_")
TMP = Path(os.environ["ENVFAM_TEST_TMP"])
os.environ["EF_RUNS_DIR"] = str(TMP / "runs")
os.environ.setdefault("EF_SCALE", "pilot")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from torch import nn  # noqa: E402

from fake_layout import N_BLOCKS, N_LLM, N_TOP, default_units  # noqa: E402,F401

D, H, A, S, T_ACT = 12, 10, 7, 8, 4  # LLM width, DiT width, action dim, state dim, action horizon


class LLMLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(D, D)
        self.norm = nn.LayerNorm(D)

    def forward(self, hidden_states, attention_mask=None, past_key_value=None, use_cache=False):
        if past_key_value is not None:
            raise AssertionError("a replay must not pass the KV cache")
        h = hidden_states + torch.tanh(self.q(self.norm(hidden_states)))
        if attention_mask is not None:
            h = h * attention_mask[..., None]
        return (h,)


class Block(nn.Module):
    def __init__(self, cross: bool):
        super().__init__()
        self.cross = cross
        self.attn = nn.Linear(H, H)
        self.kv = nn.Linear(D, H) if cross else None
        self.ff = nn.Linear(H, H)
        self.norm = nn.LayerNorm(H)
        self.drop = nn.Dropout(0.3)

    def forward(self, hidden_states, encoder_hidden_states=None, temb=None):
        # token mixing (as attention), so the state token reaches the action tokens
        h = hidden_states + self.attn(self.norm(hidden_states)).mean(dim=1, keepdim=True) + temb[:, None]
        if self.cross:
            h = h + self.kv(encoder_hidden_states).mean(dim=1, keepdim=True)
        return h + self.drop(torch.tanh(self.ff(h)))


class Fake(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        bm = self.backbone.model = nn.Module()
        bm.vision = nn.Linear(3, D)
        lm = bm.language_model = nn.Module()
        lm.embed = nn.Embedding(50, D)
        lm.model = nn.Module()
        lm.model.layers = nn.ModuleList([LLMLayer() for _ in range(N_LLM)])
        ah = self.action_head = nn.Module()
        ah.vlln = nn.LayerNorm(D)
        ah.state_encoder = nn.Linear(S, H)
        ah.action_encoder = nn.Linear(A, H)
        ah.action_decoder = nn.Linear(H, A)
        ah.position_embedding = nn.Embedding(T_ACT + 1, H)
        ah.model = nn.Module()
        ah.model.timestep_encoder = nn.Linear(1, H)
        ah.model.transformer_blocks = nn.ModuleList([Block(cross=i % 2 == 0) for i in range(N_BLOCKS)])
        ah.model.proj_out_1 = nn.Linear(H, H)
        ah.model.proj_out_2 = nn.Linear(H, H)
        # GR00T's default scope: vision, embeddings and all but the top LLM layers frozen.
        bm.vision.requires_grad_(False)
        lm.embed.requires_grad_(False)
        for layer in lm.model.layers[:N_LLM - N_TOP]:
            layer.requires_grad_(False)

    def forward(self, inputs):
        dev = self.action_head.vlln.weight.device
        x = self.backbone.model.vision(inputs["pixels"].to(dev))
        x = torch.cat([x, self.backbone.model.language_model.embed(inputs["ids"].to(dev))], dim=1)
        mask = torch.ones(x.shape[:2], device=dev)
        for layer in self.backbone.model.language_model.model.layers:
            x = layer(x, attention_mask=mask, past_key_value=None, use_cache=False)[0]
        vl = self.action_head.vlln(x)
        action = inputs["action"].to(dev)
        noise = torch.randn_like(action)
        t = torch.rand(action.shape[0], 1, device=dev)
        temb = self.action_head.model.timestep_encoder(t)
        ah = self.action_head
        tokens = torch.cat([ah.state_encoder(inputs["state"].to(dev))[:, None],
                            ah.action_encoder((1 - t[:, :, None]) * noise + t[:, :, None] * action)], dim=1)
        h = tokens + ah.position_embedding.weight[None]
        for i, block in enumerate(ah.model.transformer_blocks):
            if i % 2 == 0:
                h = block(h, encoder_hidden_states=vl, temb=temb)  # positional and keyword arguments
            else:
                h = block(hidden_states=h, temb=temb)
        h = ah.model.proj_out_2(torch.relu(ah.model.proj_out_1(h)))
        pred = ah.action_decoder(h)[:, 1:]
        return {"loss": (pred - (action - noise)).square().mean()}


# --- Data -------------------------------------------------------------------------------------------------


def make_sample(processor, mcfg, demos, episode, step):
    return {"letter": demos.letter, "episode": episode, "step": step}


def collate(samples):
    gens = [torch.Generator().manual_seed(1000 * ord(s["letter"]) + 50 * s["episode"] + s["step"]) for s in samples]
    return {"inputs": {
        "pixels": torch.stack([torch.randn(3, 3, generator=g) for g in gens]),
        "ids": torch.tensor([[ord(s["letter"]) % 50, 3] for s in samples]),
        "state": torch.stack([torch.randn(S, generator=g) for g in gens]),
        "action": torch.stack([torch.randn(T_ACT, A, generator=g) for g in gens]),
    }}


class Proc:
    training = True
    collator = staticmethod(collate)

    def eval(self):
        self.training = False

    def train(self):
        self.training = True


def demos(letter: str, n_episodes: int = 10, length: int = 20):
    from envfam.data import TaskDemos

    return TaskDemos(letter, [list(range(length + e)) for e in range(n_episodes)], T_ACT)


def install():
    """Make envfam.data build fake samples."""
    import envfam.data

    envfam.data.make_sample = make_sample


def clear_runs():
    import shutil

    shutil.rmtree(TMP / "runs", ignore_errors=True)
    (TMP / "runs").mkdir(parents=True)
