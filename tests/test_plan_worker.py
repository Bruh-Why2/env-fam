"""Run names and unit choice (envfam/runs.py), the plan (envfam/plan.py), the worker (envfam/worker.py) with
stand-in commands, and the report's decision (envfam/report.py) on made-up results.

    python tests/test_plan_worker.py
"""

import fakes  # noqa: F401  (first: sets the runs directory)
import io
import json
from contextlib import redirect_stdout
import os
from pathlib import Path
import signal
import sys
import time
import unittest
from unittest.mock import patch

from envfam import plan as planmod
from envfam import worker
from envfam.config import RECIPE, RUNS_DIR
from envfam.runs import Run
from envfam.units import choose_units, random_units, ranking

FAKE_ITEM = str(Path(__file__).with_name("fake_item.py"))


def fake_command(item):
    cmd = [sys.executable, FAKE_ITEM, item["kind"], item["run"]]
    if item["kind"] == "eval":
        cmd += [item["weights"], ",".join(planmod.eval_todo(item))]
    return cmd


def run_worker(sleep=lambda s: None, argv=("worker",), **env):
    """worker.main() with stand-in commands and no waiting; returns (exit code, output)."""
    out = io.StringIO()
    code = 0
    handlers = signal.getsignal(signal.SIGUSR1), signal.getsignal(signal.SIGTERM)
    with patch.object(worker, "command", fake_command), patch.object(worker.time, "sleep", sleep), \
            patch.dict("os.environ", env), patch.object(sys, "argv", list(argv)), redirect_stdout(out):
        try:
            worker.main()
        except SystemExit as e:
            code = e.code
        finally:
            signal.signal(signal.SIGUSR1, handlers[0])
            signal.signal(signal.SIGTERM, handlers[1])
    return code, out.getvalue()


class Exited:
    """A finished subprocess, for worker.finish."""

    def __init__(self, code):
        self.returncode = code


class RunTests(unittest.TestCase):
    def test_names(self):
        self.assertEqual(Run("libero").tasks, ("A", "B", "D", "E", "J"))
        r = Run("libero/F/swap2")
        self.assertEqual((r.start, r.task, r.budget, r.stage), ("libero", "F", ("swap", 2), 3))
        self.assertEqual(r.ranking_run.name, "base/F")
        self.assertEqual(Run("base/G/top8").ranking_run.name, "base/G")
        self.assertIsNone(Run("libero/I/rand2").ranking_run)
        self.assertEqual(Run("base/F").save_at, RECIPE.speed_snapshots)  # budget tasks only
        self.assertEqual(Run("base/C").save_at, ())
        self.assertEqual(Run("libero/F/top2").save_at, ())
        alone = Run("libero/F/interface")
        self.assertEqual((alone.start, alone.task, alone.budget, alone.stage), ("libero", "F", ("interface", 0), 3))
        self.assertIsNone(alone.ranking_run)
        self.assertEqual([(r.budget, r.draw, r.stage) for r in map(Run, planmod.random_runs("F"))],
                         [(("rand", 2), 0, 3), (("rand", 2), 1, 3), (("rand", 2), 2, 3)])
        self.assertIsNone(Run("base/F/rand2c").ranking_run)
        self.assertEqual(alone.save_at, RECIPE.speed_snapshots)
        whole, pair = Run("libero/F/frozen/all"), Run("libero/F/frozen/swap2")
        self.assertEqual((whole.budget, whole.stage, whole.interface_frozen, whole.ranking_run), (None, 3, True, None))
        self.assertEqual((pair.budget, pair.stage, pair.interface_frozen, pair.ranking_run.name), (("swap", 2), 3, True, "base/F"))
        self.assertEqual(pair.save_at, RECIPE.speed_snapshots)
        self.assertEqual([n for n in ("libero", "base/C", "libero/F/frozen/all", "libero/F/top2", "libero/F/frozen/top2",
                                      "libero/F/interface") if Run(n).has_change_profile], ["base/C", "libero/F/frozen/all"])
        self.assertFalse(Run("libero/F/top2").interface_frozen)
        self.assertEqual([p.name for p in Run("libero/F/top2").weight_files()],
                         ["weights.safetensors", "weights.safetensors"])
        self.assertEqual(Run("libero/F/top2").weight_files()[0].parent.name, "libero")
        for bad in ("libero/A", "base/F/top0", "x/F", "base/F/foo2", "base/F/interface2", "base/F/top2b", "base/F/rand0b", "base/F/rand2a", "base",
                    "base/F/frozen/top2", "libero/F/frozen", "libero/F/frozen/interface", "libero/F/all", "libero/C/frozen/all2"):
            with self.assertRaises(ValueError):
                Run(bad)

    def test_unit_choice(self):
        fakes.clear_runs()
        units = fakes.default_units()
        values = {u: 0.1 for u in units}
        values[units[4]], values[units[7]], values[units[2]] = 0.9, 0.5, 0.5  # a tie between 7 and 2
        Run("base/F").write_json("change.json", {"units": {u: {"change": v} for u, v in values.items()}})
        self.assertEqual(ranking(Run("base/F").read_json("change.json"))[:3], [units[4], units[2], units[7]])
        self.assertEqual(choose_units(Run("base/F/top2"), units), [units[2], units[4]])  # model order
        self.assertEqual(choose_units(Run("libero/F/swap2"), units), [units[2], units[4]])  # base's ranking
        with self.assertRaises(RuntimeError):
            choose_units(Run("base/F/swap2"), units)  # libero/F's profile does not exist
        r = random_units(units, "F", 2)
        self.assertEqual(r, random_units(units, "F", 2))
        self.assertEqual(len(r), 2)
        self.assertIsNone(choose_units(Run("base/F"), units))
        self.assertEqual(choose_units(Run("base/F/rand2"), units), choose_units(Run("libero/F/rand2"), units))
        real = [f"dit.block{i:02d}" for i in range(32)] + [f"vlm.layer{i}" for i in range(12, 16)]  # GR00T's 36
        drawn = {t: [random_units(real, t, 2, d) for d in range(3)] for t in "FI"}
        self.assertEqual(drawn["F"][0], ["dit.block14", "dit.block24"])  # the pilot's draws, which must not move
        self.assertEqual(drawn["I"][0], ["dit.block12", "dit.block14"])
        for pairs in drawn.values():
            self.assertEqual(len({tuple(p) for p in pairs}), 3)  # three different pairs per task
        self.assertIsNone(choose_units(Run("libero/F/frozen/all"), units))
        for which in ("swap2", "rand2", "rand2b", "rand2c"):  # the same pairs as with the interface training
            same = f"base/F/{which}" if which.startswith("rand") else f"libero/F/{which}"
            self.assertEqual(choose_units(Run(f"libero/F/frozen/{which}"), units), choose_units(Run(same), units))
        self.assertEqual(choose_units(Run("base/F/interface"), units), [])  # no unit; None would mean all


class PlanTests(unittest.TestCase):
    def test_counts_match_plan_md(self):
        items = planmod.items()
        kinds = [i["kind"] for i in items]
        self.assertEqual(kinds.count("train"), 32 + 4 + 6 + 12)  # the pilot, interface-only, random pairs, frozen
        self.assertEqual(kinds.count("change"), 10 + 2)
        self.assertEqual(sum(len(i["tasks"]) for i in items if i["kind"] == "eval"), 58 + 12 + 6 + 50 + 36 + 60)
        self.assertEqual(len({planmod.key(i) for i in items}), len(items))

    def test_readiness(self):
        fakes.clear_runs()
        wait = {planmod.key(i): planmod.waiting_for(i) for i in planmod.items()}
        self.assertIsNone(wait["train:libero"])
        self.assertIsNone(wait["train:base/F"])
        self.assertIsNone(wait["eval:base:base:F,G,I,C,H"])
        self.assertIn("not trained", wait["train:libero/F"])
        self.assertIn("change profile", wait["train:base/F/top2"])
        Run("libero").dir.mkdir(parents=True)
        Run("libero").weights_path().write_text("")
        self.assertIn("gate", planmod.waiting_for({"kind": "train", "run": "libero/F"}))
        out = planmod.eval_dir("libero", "final")
        out.mkdir(parents=True)
        for t in "ABDEJ":
            (out / f"{t}.json").write_text(json.dumps({"success_rate": 0.5}))
        self.assertIn("gate failed", planmod.waiting_for({"kind": "train", "run": "libero/F"}))
        for t in "ABDEJ":
            (out / f"{t}.json").write_text(json.dumps({"success_rate": 0.85}))
        self.assertIsNone(planmod.waiting_for({"kind": "train", "run": "libero/F"}))


class WorkerTests(unittest.TestCase):
    def test_full_plan_runs_in_dependency_order(self):
        fakes.clear_runs()
        code, out = run_worker()
        self.assertEqual(code, 0, out)
        self.assertIn("all items done", out)
        self.assertTrue(all(planmod.is_done(i) for i in planmod.items()))
        setup = json.loads((RUNS_DIR / "_logs" / "workers.jsonl").read_text().splitlines()[-1])
        self.assertEqual((setup["gpu_slots"], setup["eval_slots"]), (2, 1))
        events = [json.loads(line) for line in (RUNS_DIR / "_logs" / "schedule.jsonl").read_text().splitlines()]
        ended = {}
        for i, e in enumerate(events):
            if e["event"] == "end":
                ended[e["item"]] = i
        starts = {e["item"]: i for i, e in enumerate(events) if e["event"] == "start"}
        self.assertLess(ended["change:base/F"], starts["train:base/F/top2"])
        self.assertLess(ended["change:libero/F"], starts["train:base/F/swap2"])
        self.assertLess(ended["eval:libero:final:A,B,D,E,J"], starts["train:libero/F"])
        # never more than 2 GPU items and 1 rollout at once
        running = {"gpu": 0, "eval": 0}
        for e in events:
            slot = "eval" if e["item"].startswith("eval:") else "gpu"
            running[slot] += 1 if e["event"] == "start" else -1
            self.assertLessEqual(running["gpu"], 2)
            self.assertLessEqual(running["eval"], 1)

    def test_a_failure_blocks_only_what_needs_it(self):
        fakes.clear_runs()
        code, out = run_worker(EF_FAKE_FAIL="change:base/F")
        self.assertEqual(code, 1, out)
        self.assertIn("FAILED change:base/F", out)
        self.assertTrue((RUNS_DIR / "_failed" / "change_base~F.json").exists())
        self.assertFalse(Run("base/F/top2").done)
        self.assertFalse(Run("libero/F/swap2").done)  # needs base/F's profile
        self.assertTrue(Run("base/G/top2").done)
        self.assertTrue(Run("base/F/swap2").done)  # needs libero/F's profile only
        code, out = run_worker()  # a rerun skips the failure ...
        self.assertEqual(code, 1)
        code, out = run_worker(argv=("worker", "--retry-failed"))  # ... until asked to retry
        self.assertEqual(code, 0, out)
        self.assertTrue(all(planmod.is_done(i) for i in planmod.items()))

    def test_stop_signal_finishes_running_items_then_exits_2(self):
        fakes.clear_runs()
        sent = []

        def signal_once(_seconds):  # Slurm's USR1, at the worker's first pause
            if not sent:
                sent.append(True)
                os.kill(os.getpid(), signal.SIGUSR1)

        code, out = run_worker(sleep=signal_once)
        self.assertEqual(code, 2, out)
        self.assertIn("starting no new items", out)
        self.assertFalse((RUNS_DIR / "_failed").exists())
        started = [json.loads(line)["item"] for line in (RUNS_DIR / "_logs" / "schedule.jsonl").read_text().splitlines()
                   if json.loads(line)["event"] == "start"]
        self.assertEqual(len(started), 3)  # the first round only: 2 GPU slots and 1 rollout slot
        self.assertTrue(all(planmod.is_done(i) for i in planmod.items() if planmod.key(i) in started))
        code, out = run_worker()  # the successor carries on
        self.assertEqual(code, 0, out)

    def test_killed_at_the_job_end_is_not_a_failure(self):
        fakes.clear_runs()
        item = {"kind": "train", "run": "base/F"}
        with redirect_stdout(io.StringIO()) as out:
            worker.finish(item, Exited(-signal.SIGTERM), time.time(), stopping=True)
            worker.finish(item, Exited(128 + signal.SIGKILL), time.time(), stopping=True)  # via a shell
        self.assertIn("interrupted", out.getvalue())
        self.assertFalse(planmod.failed_path(item).exists())
        with redirect_stdout(io.StringIO()):
            worker.finish(item, Exited(1), time.time(), stopping=True)  # an error while stopping still fails
        self.assertTrue(planmod.failed_path(item).exists())
        planmod.failed_path(item).unlink()
        with redirect_stdout(io.StringIO()):
            worker.finish(item, Exited(-signal.SIGTERM), time.time(), stopping=False)  # killed for another reason
        self.assertTrue(planmod.failed_path(item).exists())

    def test_status_shows_what_the_live_worker_runs(self):
        fakes.clear_runs()
        (RUNS_DIR / "_worker.json").write_text(json.dumps({"job": "777"}))
        (RUNS_DIR / "_logs").mkdir()
        events = [("start", "train:libero", "777"), ("start", "train:base/F", "777"), ("end", "train:base/F", "777"),
                  ("start", "train:base/G", "555")]  # 555: an earlier job's item, cut off
        (RUNS_DIR / "_logs" / "schedule.jsonl").write_text(
            "".join(json.dumps({"event": e, "item": i, "job": j, "time": 0}) + "\n" for e, i, j in events))
        with patch.object(worker, "_alive", lambda job: True):
            self.assertEqual(worker.running_now(), {"train:libero"})
            code, out = run_worker(argv=("worker", "--status"))
        self.assertEqual(code, 0)
        self.assertIn("running  train:libero\n", out)
        self.assertIn("ready    train:base/G\n", out)
        with patch.object(worker, "_alive", lambda job: False):
            self.assertEqual(worker.running_now(), set())

    def test_job_memory_reads_programs_ram_without_file_cache(self):
        # Slurm's layout: the limit on the job's cgroup, none ("max") on the step's, usage on the task's.
        job = fakes.TMP / "cgroup" / "job_1"
        task = job / "step_batch" / "task_0"
        task.mkdir(parents=True, exist_ok=True)
        gb = 2**30
        (job / "memory.max").write_text(f"{48 * gb}\n")
        (job / "memory.events").write_text("low 0\nhigh 0\nmax 812\noom 3\noom_kill 1\n")
        (job / "step_batch" / "memory.max").write_text("max\n")
        (task / "memory.max").write_text("max\n")
        (task / "memory.current").write_text(f"{47 * gb}\n")  # what sacct's MaxRSS shows
        (task / "memory.stat").write_text(f"anon {20 * gb}\nfile {27 * gb}\nkernel 0\nshmem {2 * gb}\n")
        memory = worker.job_memory([task, task.parent, job, job.parent])
        self.assertEqual(memory, {"ram_gb": 22.0, "cache_gb": 25.0, "limit_gb": 48.0, "oom": 3, "oom_kill": 1})
        self.assertEqual(worker.job_memory([]), {})

    def test_reaching_the_memory_limit_is_printed(self):
        fakes.clear_runs()
        memory = {"ram_gb": 47.5, "cache_gb": 0.4, "limit_gb": 48.0, "oom": 2, "oom_kill": 1}
        with patch.object(worker, "job_memory", lambda: memory):
            code, out = run_worker()
        self.assertEqual(code, 0, out)
        self.assertIn("MEMORY: the job reached its 48.0 GB limit (so far: 2 failed allocations, 1 processes killed)", out)
        self.assertEqual(out.count("MEMORY:"), 1)  # once per new hit, not every sample
        sample = json.loads((RUNS_DIR / "_logs" / "usage.jsonl").read_text().splitlines()[0])
        self.assertEqual(sample["oom_kill"], 1)

    def test_second_worker_refused_while_first_lives(self):
        fakes.clear_runs()
        (RUNS_DIR / "_worker.json").write_text(json.dumps({"job": "424242"}))
        with patch.object(worker, "_alive", lambda job: True), patch.object(worker, "JOB", "999"):
            with self.assertRaises(SystemExit):
                worker.acquire()
        with patch.object(worker, "_alive", lambda job: False), patch.object(worker, "JOB", "999"):
            worker.acquire()  # a dead owner's lock is taken over


class ReportTests(unittest.TestCase):
    def test_report_on_made_up_results(self):
        fakes.clear_runs()
        run_worker()
        from envfam import report

        out = fakes.TMP / "report"
        with patch.object(sys, "argv", ["report", "--out", str(out)]), redirect_stdout(io.StringIO()):
            report.main()
        text = (out / "summary.md").read_text()
        self.assertIn("**Supported**", text)
        self.assertIn("| F | yes | no | yes | yes |", text)
        rows = (out / "change_profiles.csv").read_text().splitlines()
        self.assertEqual(len(rows), 1 + 10 * len(fakes.default_units()))

    def test_supported_needs_every_condition_on_the_same_tasks(self):
        from envfam import report

        def verdict(task, libero_ok, base_ok, random_below, concentrated):
            return {"task": task, "complete": True, "learned": True, "libero_ok": libero_ok, "base_ok": base_ok,
                    "random_below": random_below, "concentrated": concentrated}

        # F and G pass the success conditions, G and I the concentration one: only G passes all of them.
        verdicts = [verdict("F", True, False, True, False), verdict("G", True, False, True, True),
                    verdict("I", False, False, False, True)]
        lines = []
        report.section_decision(lines, verdicts)
        self.assertNotIn("**Supported**", "\n".join(lines))
        verdicts[0]["concentrated"] = True  # now F and G pass everything
        lines = []
        report.section_decision(lines, verdicts)
        self.assertIn("**Supported**", "\n".join(lines))

    def test_a_task_not_learned_with_all_units_is_not_judged(self):
        from envfam import report

        def decide(rates):  # {task: success of every run on it, or (all units, few units)}
            def sr(run, task, weights="final"):
                full, few = rates[task]
                return few if run.count("/") == 2 else full
            with patch.object(report, "sr", sr), patch.object(report, "change", lambda run: None):
                lines = []
                report.section_decision(lines, [report._task_verdict(t) for t in rates])
                return "\n".join(lines)

        # All zero, as in the smoke test: 0.00 is within 0.1 of 0.00, which must not read as "works".
        text = decide({t: (0.0, 0.0) for t in "FGI"})
        self.assertIn("**Not decided**", text)
        self.assertIn("| F | not judged: all-units success 0.00 from base, 0.00 from LIBERO-GR00T | | | |", text)
        self.assertNotIn("too coarse", text)
        # One task not learned: the other two still decide.
        text = decide({"F": (0.96, 0.94), "G": (0.96, 0.94), "I": (0.04, 0.0)})
        self.assertIn("**Budget too coarse**", text)
        self.assertIn("| I | not judged", text)

    def test_interface_section_and_loss_curves(self):
        from envfam import report

        fakes.clear_runs()
        run_worker()
        log = [{"step": s, "probe": {"F:held-out": v}} for s, v in ((0, 1.2), (500, 0.3), (750, 0.15), (3000, 0.2))]
        Run("base/F/interface").dir.joinpath("train_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
        out = fakes.TMP / "report_interface"
        with patch.object(sys, "argv", ["report", "--out", str(out)]), redirect_stdout(io.StringIO()):
            report.main()
        text = (out / "summary.md").read_text()
        self.assertIn("- F: from base fails, from libero works", text)
        self.assertIn("once the environment is known", text)
        self.assertIn("## 10. Follow-up: base with random units", text)
        self.assertIn("| F | random 3 | - |", text)
        self.assertIn("F,base/F/rand2c,final,", (out / "success.csv").read_text())
        self.assertIn("| F | LIBERO-GR00T's pair | - | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | 0.88", text)
        self.assertIn("costs the old tasks less than in random pairs", text)
        self.assertIn("without the interface's help, LIBERO-GR00T's pair beats random pairs on every task", text)
        self.assertIn("- F, gap between the best and the worst of the same three pairs: 0.56 without the interface, 0.68 with it", text)
        self.assertIn("A,libero/F/top2,final,0.8", (out / "success.csv").read_text())
        self.assertIn("## 13. Follow-up: what the pairs alone cost the old ones", text)
        self.assertIn("- F: LIBERO-GR00T's pair keeps more than the 3 random pairs on average (0.80 against 0.47).", text)
        self.assertIn("A,libero/F/frozen/rand2c,final,0.5", (out / "success.csv").read_text())
        self.assertIn("| F | base | interface | 1.200 | 0.300 | - | 0.200 | 0.150 (750) |", text)
        self.assertIn("base/F/interface,750,0.15", (out / "held_out_loss.csv").read_text())
        self.assertIn("F,base/F/interface,step_000500,0.3", (out / "success.csv").read_text())

    def test_interface_outcome_needs_every_task_to_agree(self):
        from envfam.report import interface_outcome, within

        def outcome(f, i):
            return interface_outcome({("F", "base"): f[0], ("F", "libero"): f[1], ("I", "base"): i[0], ("I", "libero"): i[1]})

        self.assertIn("Supported", outcome(("fails", "works"), ("fails", "works")))
        self.assertIn("Units barely needed", outcome(("works", "works"), ("works", "works")))
        self.assertIn("Units needed", outcome(("fails", "fails"), ("fails", "fails")))
        self.assertIn("Mixed", outcome(("fails", "works"), ("works", "works")))
        self.assertIn("Not decided", outcome(("fails", "works"), ("works", None)))
        self.assertIn("Not decided", outcome(("not judged", "works"), ("fails", "works")))
        for full in range(10, 51):  # exactly 5 of 50 episodes fewer is within 0.1, 6 fewer is not
            self.assertTrue(within((full - 5) / 50, full / 50))
            self.assertFalse(within((full - 6) / 50, full / 50))

    def test_random_reading(self):
        from envfam.report import random_reading

        good, poor = "LIBERO-GR00T's pair is better", "base's pair is worse"
        for drawn, expected in (((0.70, 0.72, 0.74), (True, False)), ((0.84, 0.86, 0.88), (False, True)),
                                ((0.78, 0.80, 0.82), (False, False))):  # F's pilot numbers: 0.72 and 0.86
            text = random_reading(0.72, 0.86, list(drawn))
            self.assertEqual((good in text, poor in text), expected, text)
        self.assertIn("not finished", random_reading(0.72, 0.86, [0.8, None, 0.8]))

    def test_retention_and_frozen_readings(self):
        from envfam.report import frozen_outcome, frozen_verdict, retention_outcome, retention_verdict

        self.assertEqual(retention_verdict(0.6, 0.4), "keeps more than")
        self.assertEqual(retention_verdict(0.4, 0.6), "keeps less than")
        self.assertEqual(retention_verdict(0.5, 0.4), "keeps as much as")  # exactly 0.1 apart is not clearly more
        self.assertIn("both lost", retention_verdict(0.02, 0.0))
        self.assertIsNone(retention_verdict(None, 0.0))
        self.assertEqual(retention_verdict(0.6, [0.3, 0.4, 0.6]), "keeps more than")  # against their mean, 0.43
        self.assertEqual(retention_verdict(0.6, [0.4, 0.5, 0.6]), "keeps as much as")  # mean exactly 0.1 below
        self.assertIn("all lost", retention_verdict(0.05, [0.0, 0.09, 0.02]))
        self.assertEqual(retention_verdict(0.05, [0.0, 0.0, 0.3]), "keeps as much as")  # one pair kept something
        self.assertIsNone(retention_verdict(0.6, [0.3, None, 0.6]))
        self.assertIn("even with the interface frozen", retention_outcome({t: "and the random pairs all lost the old tasks"
                                                                           for t in "FI"}, frozen=True))
        self.assertIn("Supported", retention_outcome({"F": "keeps more than", "I": "keeps more than"}))
        self.assertIn("Opposite", retention_outcome({"F": "keeps less than", "I": "keeps less than"}))
        self.assertIn("Everything forgotten", retention_outcome({t: retention_verdict(0.0, 0.0) for t in "FI"}))
        self.assertIn("Mixed", retention_outcome({"F": "keeps more than", "I": "keeps as much as"}))
        self.assertIn("Not decided", retention_outcome({"F": "keeps more than", "I": None}))

        self.assertEqual(frozen_verdict(0.9, 0.8, [0.5, 0.6, 0.7]), "better")
        self.assertEqual(frozen_verdict(0.9, 0.8, [0.75, 0.8, 0.85]), "same")
        self.assertEqual(frozen_verdict(0.9, 0.5, [0.7, 0.7, 0.7]), "worse")
        self.assertEqual(frozen_verdict(0.2, 0.2, [0.0, 0.0, 0.0]), "not judged")
        self.assertIsNone(frozen_verdict(0.9, None, [0.0, 0.0, 0.0]))
        self.assertIn("**Supported", frozen_outcome({"F": "better", "I": "better"}))
        self.assertIn("on F only", frozen_outcome({"F": "better", "I": "worse"}))
        self.assertIn("Not supported", frozen_outcome({"F": "same", "I": "worse"}))
        self.assertIn("not even all units learned F", frozen_outcome({"F": "not judged", "I": "better"}))

    def test_memory_summary(self):
        from envfam import timing

        fakes.clear_runs()
        self.assertEqual(timing.job_memory_summary(), "Job RAM: not measured.")
        (RUNS_DIR / "_logs").mkdir()
        path = RUNS_DIR / "_logs" / "usage.jsonl"
        path.write_text("".join(json.dumps({"ram_gb": r, "limit_gb": 48.0, "oom": 0, "oom_kill": 0, "running": []}) + "\n"
                                for r in (12.0, 31.5, 20.0)))
        self.assertEqual(timing.job_memory_summary(), "Job RAM of the programs (without file cache, sampled every "
                                                      "minute): peak 31.5 GB of the job's 48 GB.")
        with open(path, "a") as f:
            f.write(json.dumps({"ram_gb": 47.9, "limit_gb": 48.0, "oom": 4, "oom_kill": 2, "running": []}) + "\n")
        self.assertIn("peak 47.9 GB of the job's 48 GB. The job reached its limit: 4 failed allocations, 2 processes "
                      "killed", timing.job_memory_summary())

    def test_projection_uses_the_slices_gpu_slots(self):
        from envfam import timing

        stats = [{"scope": "default", "steps": 100, "rate": 2.0, "wall": 3.0, "concurrent": False}]
        evals = [{"key": "eval:x", "ep_s": 40.0, "wall": 80.0, "workers": 6}]
        hours = {}
        for slots in (1, 2):
            lines = []
            timing.projection(lines, stats, evals, {"eval:x": [(0, 200)]}, slots)
            text = "\n".join(lines)
            self.assertIn(f"on {slots} GPU slot(s)", text)
            hours[slots] = float(text.split("h of work, about ")[1].split(" h")[0])
        self.assertAlmostEqual(hours[1], 2 * hours[2], delta=0.15)  # printed to 0.1 h


if __name__ == "__main__":
    unittest.main()
