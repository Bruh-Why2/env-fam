"""The per-unit change measurement (envfam/change.py) and the data split and batches (envfam/data.py).

    python tests/test_change_data.py
"""

import fakes  # noqa: F401  (first: sets the runs directory)
import unittest

import torch

from envfam.change import interface_weight_change, unit_changes
from envfam.data import Batches, batch_seed, fixed_batches, held_out_positions, split
from envfam.units import trainable_named_parameters, units

fakes.install()


def frames(n=8, letter="F"):
    return fakes.collate([{"letter": letter, "episode": 0, "step": s} for s in range(n)])["inputs"]


def model():
    torch.manual_seed(0)
    return fakes.Fake()


def after_state(m) -> dict[str, torch.Tensor]:
    """What a run's weight file holds: the default scope's parameters."""
    return {n: p.detach().clone() for n, p in trainable_named_parameters(m).items()}


class ChangeTests(unittest.TestCase):
    def test_unchanged_weights_give_zero(self):
        m = model()
        out = unit_changes(m, after_state(m), [frames(), frames(letter="G")])
        self.assertEqual(list(out), fakes.default_units())
        for u, v in out.items():
            self.assertEqual(v["change"], 0.0, u)
            self.assertEqual(v["weight_change"], 0.0, u)
        self.assertEqual(interface_weight_change(m, after_state(m)), 0.0)

    def test_planted_change_shows_only_in_its_unit_with_the_known_value(self):
        m = model()
        after = after_state(m)
        name = "action_head.model.transformer_blocks.3.ff.weight"
        after[name] = after[name] + 0.5 * torch.randn_like(after[name])
        batch = frames()
        out = unit_changes(m, after, [batch])
        for u, v in out.items():
            if u == "dit.block03.self":
                self.assertGreater(v["change"], 0.01)
            else:
                self.assertEqual(v["change"], 0.0, u)

        # Direct computation: block 3's input in the unchanged model, through both versions of block 3.
        captured = {}
        block = m.action_head.model.transformer_blocks[3]
        h = block.register_forward_pre_hook(lambda _m, a, k: captured.update(args=a, kwargs=k), with_kwargs=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            m.eval()
            with torch.no_grad():
                m(batch)
        h.remove()
        twin = fakes.Block(cross=False)
        twin.load_state_dict(block.state_dict())
        with torch.no_grad():
            twin.ff.weight.copy_(after[name])
            twin.eval()
            before = block(*captured["args"], **captured["kwargs"])
            changed = twin(*captured["args"], **captured["kwargs"])
        expected = ((changed - before).norm() / before.norm()).item()
        self.assertAlmostEqual(out["dit.block03.self"]["change"], expected, places=5)

    def test_change_is_measured_on_the_unchanged_models_inputs(self):
        """A change in block 1 must not show up in block 2 (block 2's input comes from the old model)."""
        m = model()
        after = after_state(m)
        after["action_head.model.transformer_blocks.1.attn.weight"] += 1.0
        out = unit_changes(m, after, [frames()])
        self.assertGreater(out["dit.block01.self"]["change"], 0)
        self.assertEqual(out["dit.block02.x-image"]["change"], 0.0)

    def test_llm_layers_tuple_output_and_no_cache(self):
        m = model()
        after = after_state(m)
        after["backbone.model.language_model.model.layers.3.q.weight"] += 0.3
        out = unit_changes(m, after, [frames()])
        self.assertGreater(out["vlm.layer03"]["change"], 0)
        self.assertEqual(out["vlm.layer02"]["change"], 0.0)
        self.assertGreater(out["vlm.layer03"]["weight_change"], 0)

    def test_interface_change(self):
        m = model()
        after = after_state(m)
        after["action_head.state_encoder.weight"] += 1.0
        self.assertGreater(interface_weight_change(m, after), 0)
        self.assertTrue(all(v["change"] == 0.0 for v in unit_changes(m, after, [frames()]).values()))

    def test_weights_without_the_interface(self):
        m = model()  # a frozen/all run's file holds the units only
        after = {n: v for n, v in after_state(m).items() if n.startswith(("action_head.model.transformer_blocks.",
                                                                         "backbone.model.language_model.model.layers."))}
        after["action_head.model.transformer_blocks.3.ff.weight"] += 1.0
        self.assertEqual(interface_weight_change(m, after), 0.0)
        self.assertEqual([u for u, v in unit_changes(m, after, [frames()]).items() if v["change"] > 0], ["dit.block03.self"])

    def test_missing_unit_weights_are_refused(self):
        m = model()
        after = after_state(m)
        del after["action_head.model.transformer_blocks.0.ff.weight"]
        with self.assertRaises(ValueError):
            unit_changes(m, after, [frames()])

    def test_model_weights_are_not_modified(self):
        m = model()
        before = {n: p.clone() for n, p in m.state_dict().items()}
        after = after_state(m)
        after["action_head.model.transformer_blocks.3.ff.weight"] += 1.0
        unit_changes(m, after, [frames()])
        for n, p in m.state_dict().items():
            self.assertTrue(torch.equal(p, before[n]), n)


class DataTests(unittest.TestCase):
    def test_held_out_split(self):
        d = fakes.demos("F", n_episodes=12)
        train, held = split(d, 5)
        self.assertEqual((len(train.episodes), len(held.episodes)), (7, 5))
        positions = held_out_positions("F", 12, 5)
        self.assertEqual(positions, held_out_positions("F", 12, 5))  # fixed
        self.assertNotEqual(positions, held_out_positions("G", 12, 5))  # per task
        held_ids = {id(e) for e in held.episodes}
        self.assertFalse(held_ids & {id(e) for e in train.episodes})  # disjoint
        self.assertEqual(held_ids | {id(e) for e in train.episodes}, {id(e) for e in d.episodes})
        with self.assertRaises(ValueError):
            split(d, 12)

    def test_batches_are_fixed_per_step_and_shared_by_runs_of_a_task(self):
        a = Batches({"F": fakes.demos("F")}, fakes.Proc(), {}, 8, 10)
        b = Batches({"F": fakes.demos("F")}, fakes.Proc(), {}, 8, 10)
        self.assertEqual(a.picks(3), b.picks(3))
        self.assertNotEqual(a.picks(3), a.picks(4))
        self.assertEqual(a.seed, batch_seed(("F",)))
        self.assertNotEqual(a.seed, batch_seed(("G",)))
        for k, v in a[3].items():
            self.assertTrue(torch.equal(v, b[3][k]))

    def test_multitask_batches_draw_every_task_about_equally(self):
        letters = ("A", "B", "D", "E", "J")
        bat = Batches({t: fakes.demos(t, n_episodes=3 + i) for i, t in enumerate(letters)}, fakes.Proc(), {}, 16, 500)
        counts = {t: 0 for t in letters}
        for step in range(500):
            for t, _, _ in bat.picks(step):
                counts[t] += 1
        for t, n in counts.items():
            self.assertAlmostEqual(n / 8000, 0.2, delta=0.02, msg=t)

    def test_fixed_batches_chunks(self):
        got = fixed_batches(fakes.demos("F"), 10, fakes.Proc(), {}, size=4)
        self.assertEqual([b["action"].shape[0] for b in got], [4, 4, 2])


if __name__ == "__main__":
    unittest.main()
