"""Units, scopes, weight files, the training loop and the rollout noise seed (envfam/units.py, envfam/model.py,
envfam/train.py, envfam/eval/serve.py), on the CPU fake.

    python tests/test_model_train.py
"""

import fakes  # noqa: F401  (first: sets the runs directory)
import copy
import json
from pathlib import Path
import tempfile
import unittest

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

from envfam.data import Batches
from envfam.eval.serve import observation_seed
from envfam.model import load_weights, save_weights
from envfam.train import train
from envfam.units import apply_scope, check_layout, trainable_named_parameters, unit_of, units

fakes.install()


def model():
    torch.manual_seed(0)
    return fakes.Fake()


def batches(steps, letters=("F",)):
    return Batches({t: fakes.demos(t) for t in letters}, fakes.Proc(), {}, batch_size=4, num_steps=steps)


class UnitTests(unittest.TestCase):
    def test_units_in_model_order_and_stable_under_scope(self):
        m = model()
        self.assertEqual(list(units(m)), fakes.default_units())
        apply_scope(m, ["dit.block03.self"])  # freezes the LLM layers ...
        self.assertEqual(list(units(m)), fakes.default_units())  # ... which stay units

    def test_layout_check_refuses_another_layout(self):
        with self.assertRaises(RuntimeError):
            check_layout(model())  # 8 blocks and 2 LLM layers, not GR00T's 32 and 4

    def test_scope_keeps_interface_and_chosen_units(self):
        m = model()
        default = set(trainable_named_parameters(m))
        prefixes = {u: p for u, (_, p) in units(m).items()}
        chosen = ["dit.block02.x-image", "vlm.layer03"]
        apply_scope(m, chosen)
        expected = {n for n in default if unit_of(n, prefixes) in (None, *chosen)}
        self.assertEqual(set(trainable_named_parameters(m)), expected)
        interface = {n for n in expected if unit_of(n, prefixes) is None}
        self.assertTrue(any(n.startswith("action_head.state_encoder") for n in interface))
        self.assertTrue(any(n.startswith("action_head.model.proj_out_1") for n in interface))
        self.assertTrue(any(n.startswith("action_head.model.timestep_encoder") for n in interface))
        alone = model()
        apply_scope(alone, [])  # the interface-only runs
        self.assertEqual(set(trainable_named_parameters(alone)), interface)
        units_only = model()
        apply_scope(units_only, chosen, interface=False)  # the frozen-interface runs
        self.assertEqual(set(trainable_named_parameters(units_only)), expected - interface)
        every_unit = model()
        apply_scope(every_unit, None, interface=False)
        self.assertEqual(set(trainable_named_parameters(every_unit)), default - interface)
        with self.assertRaises(ValueError):
            apply_scope(model(), ["dit.block99.self"])
        with self.assertRaises(ValueError):
            apply_scope(model(), [], interface=False)  # nothing would train

    def test_default_scope_is_unchanged(self):
        m = model()
        before = set(trainable_named_parameters(m))
        apply_scope(m, None)
        self.assertEqual(set(trainable_named_parameters(m)), before)


class TrainTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_only_the_scope_changes(self):
        m = model()
        apply_scope(m, ["dit.block05.self"])
        start = copy.deepcopy(m.state_dict())
        train(self.dir, m, batches(6), 6, {}, num_workers=0)
        trainable = set(trainable_named_parameters(m))
        for name, value in m.state_dict().items():
            if name in trainable:
                self.assertFalse(torch.equal(value, start[name]), f"{name} should have trained")
            else:
                self.assertTrue(torch.equal(value, start[name]), f"{name} must stay frozen")
        self.assertEqual(set(load_file(str(self.dir / "weights.safetensors"))), trainable)
        self.assertFalse((self.dir / "resume.pt").exists())

    def test_interface_only_training_learns_and_leaves_every_unit(self):
        m = model()
        apply_scope(m, [])
        start = copy.deepcopy(m.state_dict())
        train(self.dir, m, batches(6), 6, {}, save_at=(2,), num_workers=0)
        saved = set(load_file(str(self.dir / "weights.safetensors")))
        self.assertEqual(saved, set(trainable_named_parameters(m)))
        self.assertEqual(saved, set(load_file(str(self.dir / "step_000002.safetensors"))))
        changed = {n for n, v in m.state_dict().items() if not torch.equal(v, start[n])}
        self.assertEqual(changed, saved)

    def test_frozen_interface_training_changes_only_the_units(self):
        for chosen in (["dit.block00.x-text", "vlm.layer03"], ["dit.block05.self", "dit.block06.x-image"], None):
            with self.subTest(chosen=chosen):
                m = model()
                apply_scope(m, chosen, interface=False)
                start, where = copy.deepcopy(m.state_dict()), self.dir / str(chosen)
                where.mkdir()
                train(where, m, batches(6), 6, {}, num_workers=0)
                prefixes = {u: p for u, (_, p) in units(m).items()}
                changed = {n for n, v in m.state_dict().items() if not torch.equal(v, start[n])}
                self.assertEqual(changed, set(load_file(str(where / "weights.safetensors"))))
                self.assertEqual({unit_of(n, prefixes) for n in changed}, set(chosen or prefixes))

    def test_snapshots_and_weight_round_trip(self):
        m = model()
        train(self.dir, m, batches(6), 6, {}, save_at=(2, 4), num_workers=0)
        for s in (2, 4):
            self.assertTrue((self.dir / f"step_{s:06d}.safetensors").exists())
        fresh = model()
        load_weights(fresh, self.dir / "weights.safetensors", expect=set(trainable_named_parameters(fresh)))
        for (n, a), b in zip(m.state_dict().items(), fresh.state_dict().values()):
            self.assertTrue(torch.equal(a, b), n)
        with self.assertRaises(ValueError):
            load_weights(fresh, self.dir / "weights.safetensors", expect={"action_head.vlln.weight"})

    def test_weight_file_is_the_file_safetensors_writes(self):
        m = model()
        with torch.no_grad():  # a bf16 tensor (saved as fp32) and a 0-d one, as GR00T's model may hold
            m.extra_bf16 = torch.nn.Parameter(torch.randn(3, 5).to(torch.bfloat16))
            m.extra_scalar = torch.nn.Parameter(torch.tensor(2.5))
        extra = {"run": "libero/F", "units": ["vlm.layer03"]}
        save_weights(m, self.dir / "ours.safetensors", extra)
        expected = {n: p.detach().float().contiguous() for n, p in sorted(trainable_named_parameters(m).items())}
        save_file(expected, str(self.dir / "theirs.safetensors"), metadata={"extra": json.dumps(extra)})
        ours = load_file(str(self.dir / "ours.safetensors"))
        self.assertEqual(list(ours), list(load_file(str(self.dir / "theirs.safetensors"))))
        for name, value in expected.items():
            self.assertEqual(ours[name].dtype, torch.float32)
            self.assertTrue(torch.equal(ours[name], value), name)
        with safe_open(str(self.dir / "ours.safetensors"), "pt") as f:
            self.assertEqual(json.loads(f.metadata()["extra"]), extra)
        self.assertEqual((self.dir / "ours.safetensors").stat().st_size, (self.dir / "theirs.safetensors").stat().st_size)
        self.assertFalse((self.dir / "ours.safetensors.tmp").exists())

    def test_interrupted_training_resumes_identically(self):
        steps = 12  # save_every = 4
        for d in ("ref", "cut"):
            (self.dir / d).mkdir()
        ref = model()
        train(self.dir / "ref", ref, batches(steps), steps, {}, num_workers=0)
        cut = model()
        train(self.dir / "cut", cut, batches(steps), steps, {}, num_workers=0, stop_after=6)  # checkpoint at 4
        self.assertTrue((self.dir / "cut" / "resume.pt").exists())
        torch.manual_seed(123)  # a new process would not have the old RNG state
        resumed = model()
        train(self.dir / "cut", resumed, batches(steps), steps, {}, num_workers=0)
        for (n, a), b in zip(ref.state_dict().items(), resumed.state_dict().values()):
            self.assertTrue(torch.equal(a, b), f"{n} differs after resuming")
        lines = (self.dir / "cut" / "train_log.jsonl").read_text().splitlines()
        steps_logged = [json.loads(line)["step"] for line in lines]
        self.assertEqual(steps_logged, sorted(set(steps_logged)), "each step is logged once")

    def test_resume_refuses_another_scope(self):
        m = model()
        (self.dir / "r").mkdir()
        train(self.dir / "r", m, batches(12), 12, {}, num_workers=0, stop_after=5)
        other = model()
        apply_scope(other, ["dit.block00.x-text"])
        with self.assertRaises(ValueError):
            train(self.dir / "r", other, batches(12), 12, {}, num_workers=0)

    def test_probe_losses_are_fixed(self):
        m = model()
        probes = {"F:held-out": fakes.collate([{"letter": "F", "episode": 0, "step": s} for s in range(4)])["inputs"]}
        from envfam.train import probe_losses

        torch.manual_seed(1)
        a = probe_losses(m, probes)
        torch.manual_seed(2)
        self.assertEqual(a, probe_losses(m, probes))


class RolloutSeedTests(unittest.TestCase):
    def test_seed_is_fixed_by_the_observation(self):
        import numpy as np

        def obs(pixel=0, text="open the drawer"):
            image = np.zeros((1, 4, 4, 3), np.uint8)
            image[0, 0, 0, 0] = pixel
            return {"video.image": image, "state.eef": np.arange(7.0), "annotation.task": (text,)}

        a = obs()
        reordered = dict(reversed(list(a.items())))
        self.assertEqual(observation_seed(a), observation_seed(reordered))  # key order does not matter
        self.assertEqual(observation_seed(a), observation_seed(obs()))  # same content, same seed
        self.assertNotEqual(observation_seed(a), observation_seed(obs(pixel=1)))
        self.assertNotEqual(observation_seed(a), observation_seed(obs(text="close the drawer")))
        self.assertEqual(observation_seed({"x": torch.arange(3.0)}), observation_seed({"x": np.arange(3.0, dtype=np.float32)}))


if __name__ == "__main__":
    unittest.main()
