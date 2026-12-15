"""The pilot's work items (PLAN.md sections 2-6, and the follow-ups of 10 to 14) and when each can run.

An item is one of
    {"kind": "train",  "run": "libero/F/top2"}
    {"kind": "change", "run": "base/F"}
    {"kind": "eval",   "run": "base/F", "weights": "final", "tasks": ["F"]}     ("base" = the base model)
listed in priority order. An item is done when its output exists (weights, change.json, one result
file per task), so the plan is recomputed from the files at any time and a rerun skips finished work.
A failed item is marked by RUNS_DIR/_failed/<item>.json (envfam/worker.py writes it).

States: done, running (given by the worker), failed, ready (can run now), waiting (waiting_for says why).
"""

import json

from envfam.config import BUDGET_TASKS, CHECK, FAMILIAR, FOLLOWUP_TASKS, RECIPE, RUNS_DIR
from envfam.runs import STARTS, Run, eval_dir


def stage3_runs(task: str) -> list[str]:
    runs = [f"{start}/{task}/top{k}" for start in STARTS for k in RECIPE.budgets]
    runs += [f"{start}/{task}/swap{RECIPE.control_k}" for start in STARTS]
    runs.append(f"libero/{task}/rand{RECIPE.control_k}")
    return runs


def random_runs(task: str) -> list[str]:
    """Base with random units, one run per draw; the first draw is the pair of libero/<task>/rand<k>."""
    return [f"base/{task}/rand{RECIPE.control_k}{'' if d == 0 else chr(ord('a') + d)}" for d in range(RECIPE.random_draws)]


def retention_runs(task: str) -> list[str]:
    """LIBERO-GR00T after learning `task` in different ways: rolled out on its own old tasks (PLAN.md section 12)."""
    k = RECIPE.control_k
    return [f"libero/{task}"] + [f"libero/{task}/{which}" for which in (f"top{k}", f"swap{k}", f"rand{k}", "interface")]


def frozen_runs(task: str) -> list[str]:
    """LIBERO-GR00T learning `task` with its interface frozen: all units, then the pairs (PLAN.md section 13)."""
    k = RECIPE.control_k
    drawn = [run.split("/")[-1] for run in random_runs(task)]
    return [f"libero/{task}/frozen/{which}" for which in ("all", f"top{k}", f"swap{k}", *drawn)]


def items() -> list[dict]:
    def train(run):
        return {"kind": "train", "run": run}

    def evaluate(run, tasks, weights="final"):
        return {"kind": "eval", "run": run, "weights": weights, "tasks": list(tasks)}

    check = [t for t in BUDGET_TASKS] + [t for t in CHECK if t not in BUDGET_TASKS]  # budget tasks first
    plan = [train("libero")]
    plan += [train(f"base/{t}") for t in check]
    plan.append(evaluate("base", check, weights="base"))  # floors of the base model
    plan += [{"kind": "change", "run": f"base/{t}"} for t in check]
    plan.append(evaluate("libero", FAMILIAR))  # the gate: LIBERO-GR00T on its own tasks
    plan.append(evaluate("libero", check))  # floors of LIBERO-GR00T (task leakage)
    plan += [train(f"libero/{t}") for t in check]
    plan += [{"kind": "change", "run": f"libero/{t}"} for t in check]
    for start in ("base", "libero"):
        plan += [evaluate(f"{start}/{t}", [t]) for t in check]
    for t in BUDGET_TASKS:  # learning speed
        for start in ("base", "libero"):
            plan += [evaluate(f"{start}/{t}", [t], weights=f"step_{s:06d}") for s in RECIPE.speed_snapshots]
    for t in BUDGET_TASKS:
        plan += [train(run) for run in stage3_runs(t)]
    for t in BUDGET_TASKS:
        plan += [evaluate(run, [t]) for run in stage3_runs(t)]
    interface = [(f"{start}/{t}/interface", t) for t in FOLLOWUP_TASKS for start in STARTS]
    plan += [train(run) for run, _ in interface]
    plan += [evaluate(run, [t]) for run, t in interface]
    plan += [evaluate(run, [t], weights=f"step_{s:06d}") for run, t in interface for s in RECIPE.speed_snapshots]
    drawn = [(run, t) for t in FOLLOWUP_TASKS for run in random_runs(t)]
    plan += [train(run) for run, _ in drawn]
    plan += [evaluate(run, [t]) for run, t in drawn]
    for t in FOLLOWUP_TASKS:
        plan += [evaluate(run, FAMILIAR) for run in retention_runs(t)]
    frozen = [(run, t) for t in FOLLOWUP_TASKS for run in frozen_runs(t)]
    plan += [train(run) for run, _ in frozen]
    plan += [{"kind": "change", "run": run} for run, _ in frozen if Run(run).has_change_profile]
    plan += [evaluate(run, [t]) for run, t in frozen]
    plan += [evaluate(run, [t], weights=f"step_{s:06d}") for run, t in frozen for s in RECIPE.speed_snapshots]
    plan += [evaluate(run, FAMILIAR) for run, _ in frozen]  # what the units alone cost the old tasks
    return plan


def key(item: dict) -> str:
    if item["kind"] == "eval":
        return f"eval:{item['run']}:{item['weights']}:{','.join(item['tasks'])}"
    return f"{item['kind']}:{item['run']}"


def file_name(item: dict) -> str:
    return key(item).replace("/", "~").replace(":", "_").replace(",", "")


def eval_todo(item: dict) -> list[str]:
    out = eval_dir(item["run"], item["weights"])
    return [t for t in item["tasks"] if not (out / f"{t}.json").exists()]


def is_done(item: dict) -> bool:
    if item["kind"] == "train":
        return Run(item["run"]).done
    if item["kind"] == "change":
        return Run(item["run"]).change_path.exists()
    return not eval_todo(item)


def gate() -> tuple[bool | None, float | None]:
    """(passed, mean success) of LIBERO-GR00T on its own tasks; (None, None) until all are evaluated."""
    out = eval_dir("libero", "final")
    files = [out / f"{t}.json" for t in FAMILIAR]
    if not all(f.exists() for f in files):
        return None, None
    mean = sum(json.loads(f.read_text())["success_rate"] for f in files) / len(files)
    return mean >= RECIPE.gate, mean


def waiting_for(item: dict) -> str | None:
    """Why an item cannot run yet (None: it can)."""
    if item["kind"] == "eval":
        if item["run"] == "base":
            return None
        run = Run(item["run"])
        return None if run.weights_path(item["weights"]).exists() else f"{run} not trained"
    run = Run(item["run"])
    if item["kind"] == "change":
        return None if run.done else f"{run} not trained"
    if run.start_run and not run.start_run.done:
        return f"{run.start_run} not trained"
    if run.start == "libero":
        passed, mean = gate()
        if passed is None:
            return "LIBERO-GR00T's own tasks not evaluated yet (gate)"
        if not passed:
            return f"gate failed: LIBERO-GR00T's mean success {mean:.2f} < {RECIPE.gate} (README: train it longer)"
    source = run.ranking_run
    if source is not None and not source.change_path.exists():
        return f"change profile of {source} missing"
    return None


def failed_path(item: dict):
    return RUNS_DIR / "_failed" / f"{file_name(item)}.json"


def state(item: dict, running: set[str]) -> str:
    """done / running / failed / ready / waiting (running: keys of the items a live worker is running)."""
    if is_done(item):
        return "done"
    if key(item) in running:
        return "running"
    if failed_path(item).exists():
        return "failed"
    return "ready" if waiting_for(item) is None else "waiting"
