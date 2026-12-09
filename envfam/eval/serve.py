"""Serve a run's policy to the LIBERO client over ZMQ (GR00T's PolicyServer protocol).

    python -m envfam.eval.serve --run libero/F --weights final --port 5555

--run base serves the base model. Runs in the GR00T environment on the GPU; the simulator runs in its
own environment (envfam/eval/libero_client.py), as in NVIDIA's LIBERO evaluation. Copied from
vla-unlearning's vlu/eval/serve.py.

Rollout noise: the flow-matching sampler draws noise from torch's global generator. The client runs several
simulators against one server, so the order of requests varies from run to run; seeding once at start would
give each episode different noise every time. Instead each request reseeds from a hash of its observation
(and RECIPE.eval_seed): the same observation always gets the same noise, whatever the order.
"""

import argparse
import hashlib

import numpy as np
import torch

from envfam.config import EMBODIMENT, RECIPE
from envfam.model import build_processor, gr00t_config, load_run_model
from envfam.runs import Run


def observation_seed(observation) -> int:
    """A seed fixed by the observation's content (keys, strings, array dtypes, shapes and bytes) and eval_seed."""
    h = hashlib.blake2b(f"eval_seed={RECIPE.eval_seed}".encode(), digest_size=8)

    def feed(x):
        if isinstance(x, dict):
            h.update(b"{%d" % len(x))
            for k in sorted(x, key=str):
                h.update(str(k).encode() + b":")
                feed(x[k])
        elif isinstance(x, (list, tuple)):
            h.update(b"[%d" % len(x))
            for v in x:
                feed(v)
        elif isinstance(x, (np.ndarray, np.generic, torch.Tensor)):
            a = np.ascontiguousarray(x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x)
            h.update(f"{a.dtype}{a.shape}".encode())
            h.update(a.tobytes())
        else:
            h.update(repr(x).encode())

    feed(observation)
    return int.from_bytes(h.digest(), "little") % 2**63


def make_policy(model, processor):
    """GR00T's Gr00tPolicy built from an in-memory model and processor instead of a checkpoint directory:
    the attributes set here are exactly the ones Gr00tPolicy.__init__ sets after loading."""
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    from gr00t.policy.policy import BasePolicy

    class RunPolicy(Gr00tPolicy):
        def __init__(self):
            BasePolicy.__init__(self, strict=True)
            model.eval()
            # bf16, as NVIDIA's Gr00tPolicy (training runs under bf16 autocast, so linear layers already
            # computed in bf16 there).
            self.model = model.to(dtype=torch.bfloat16)
            processor.eval()
            self.processor = processor
            self.embodiment_tag = EmbodimentTag(EMBODIMENT)
            self.modality_configs = processor.get_modality_configs()[EMBODIMENT]
            self.collate_fn = processor.collator
            self.language_key = self.modality_configs["language"].modality_keys[0]

    return RunPolicy()


def seeded_sim_policy(policy):
    """GR00T's Gr00tSimPolicyWrapper (the object PolicyServer serves) with each get_action request reseeded
    from its observation; see the module doc. Says so on the first request, so the server log shows it ran."""
    from gr00t.policy.gr00t_policy import Gr00tSimPolicyWrapper

    class SeededSimPolicy(Gr00tSimPolicyWrapper):
        announced = False

        def get_action(self, observation, *args, **kwargs):
            seed = observation_seed(observation)
            if not SeededSimPolicy.announced:
                print(f"rollout noise: first request seeded with {seed}", flush=True)
                SeededSimPolicy.announced = True
            torch.manual_seed(seed)
            return super().get_action(observation, *args, **kwargs)

    return SeededSimPolicy(policy)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help='run name, or "base"')
    parser.add_argument("--weights", default="final", help='"final", a snapshot like step_000500, or "base"')
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    from gr00t.policy.server_client import PolicyServer

    files = [] if args.run == "base" else Run(args.run).weight_files(args.weights)
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"weights missing: {missing}")
    config = gr00t_config()
    policy = make_policy(load_run_model(config, files), build_processor(config))
    print(f"serving {args.run} ({args.weights}) on port {args.port}; rollout noise seeded per observation "
          f"(eval_seed {RECIPE.eval_seed})", flush=True)
    PolicyServer(policy=seeded_sim_policy(policy), host="127.0.0.1", port=args.port).run()


if __name__ == "__main__":
    main()
