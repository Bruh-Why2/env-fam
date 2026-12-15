"""Speed, memory and the projected pilot time: section 7 of the report (envfam/report.py).

Reads the training logs (steps/s, data wait, GPU memory), the worker's schedule (item start and end times,
to tell solo from concurrent training and to get load overheads), its usage log (the job's RAM), its setup
(GPU slice and slots) and the rollout results (seconds per episode). In the smoke test it projects the
pilot's time from them, for the slice the smoke test ran on.
"""

import json
import math
import statistics

from envfam.config import FAMILIAR, PILOT_BUDGET_TASKS, PILOT_CHECK, PILOT_FOLLOWUP_TASKS, RUNS_DIR, SCALE, Recipe
from envfam.plan import frozen_runs, items, key, retention_runs
from envfam.runs import Run, eval_result

def worker_setup() -> dict:
    """The last worker's setup (slice, gpu_slots, eval_slots, cpus), from envfam/worker.py's workers.jsonl."""
    path = RUNS_DIR / "_logs" / "workers.jsonl"
    lines = path.read_text().splitlines() if path.exists() else []
    return json.loads(lines[-1]) if lines else {}


def schedule() -> dict[str, list[tuple[float, float]]]:
    """{item key: [(start, end)]} from the worker's schedule log."""
    path = RUNS_DIR / "_logs" / "schedule.jsonl"
    spans, open_ = {}, {}
    if path.exists():
        for line in path.read_text().splitlines():
            e = json.loads(line)
            if e["event"] == "start":
                open_[e["item"]] = e["time"]
            elif e["item"] in open_:
                spans.setdefault(e["item"], []).append((open_.pop(e["item"]), e["time"]))
    return spans


def job_memory_summary() -> str:
    """One line from the worker's memory samples (envfam.worker.job_memory): the programs' peak RAM, the
    job's limit, and whether the limit was hit."""
    path = RUNS_DIR / "_logs" / "usage.jsonl"
    samples = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    ram = [s["ram_gb"] for s in samples if s.get("ram_gb") is not None]
    if not ram:
        return "Job RAM: not measured."
    limit = next((s["limit_gb"] for s in reversed(samples) if s.get("limit_gb")), None)
    oom, killed = (max((s.get(k) or 0 for s in samples), default=0) for k in ("oom", "oom_kill"))
    line = f"Job RAM of the programs (without file cache, sampled every minute): peak {max(ram):.1f} GB"
    line += f" of the job's {limit:.0f} GB." if limit else "."
    if oom or killed:
        line += f" The job reached its limit: {oom} failed allocations, {killed} processes killed (MEMORY lines in the job's output)."
    threads = [s["threads"] for s in samples if s.get("threads") is not None]
    if threads:
        limit = next((s["thread_limit"] for s in reversed(samples) if "thread_limit" in s), None)
        line += f" Threads of the user on the node: peak {max(threads)} (limit {limit or 'none'})."
    return line


def _yn(x) -> str:
    return "-" if x is None else ("yes" if x else "no")


def training_stats(spans: dict) -> list[dict]:
    """Per trained run: speed (median of the logged windows after the first), data wait, memory, wall time,
    and whether another GPU item ran during most of it."""
    gpu_spans = [(k, s) for k, v in spans.items() if not k.startswith("eval:") for s in v]
    stats = []
    for item in items():
        if item["kind"] != "train":
            continue
        run = Run(item["run"])
        log = [r for r in run.train_log() if "steps_per_s" in r]
        if len(log) < 2:
            continue
        own = spans.get(key(item), [])
        concurrent = None
        if own:
            s0, e0 = own[-1]
            others = sum(max(0, min(e, e0) - max(s, s0)) for k, (s, e) in gpu_spans if k != key(item))
            concurrent = others / max(1e-9, e0 - s0) > 0.5
        info = run.read_json("run.json") if (run.dir / "run.json").exists() else {}
        stats.append({
            "run": run.name, "scope": "units" if run.budget else "default", "steps": run.steps,
            "params": info.get("model", {}).get("trainable_params"),
            "rate": statistics.median(r["steps_per_s"] for r in log[1:]),
            "wait": statistics.median(r["data_wait_frac"] for r in log[1:]),
            "peak": max(r.get("peak_mem_gb", 0) for r in log),
            "reserved": max(r.get("peak_reserved_gb", 0) for r in log),
            "device": max(r.get("device_used_gb", 0) for r in log),
            "device_total": max(r.get("device_total_gb", 0) for r in log),
            "wall": sum(e - s for s, e in own) / 60 if own else None, "concurrent": concurrent,
        })
    return stats


def rollout_stats() -> list[dict]:
    out = []
    for item in items():
        if item["kind"] != "eval":
            continue
        for t in item["tasks"]:
            r = eval_result(item["run"], item["weights"], t)
            if r and any("seconds" in e for e in r["episodes"]):
                out.append({"key": key(item), "task": t, "episodes": len(r["episodes"]),
                            "ep_s": statistics.mean(e["seconds"] for e in r["episodes"] if "seconds" in e),
                            "wall": r["wall_s_since_start"], "workers": r.get("sim_workers") or 1})
    return out


def section(lines: list[str]) -> None:
    spans = schedule()
    stats = training_stats(spans)
    setup = worker_setup()
    lines += ["## 7. Speed and memory", ""]
    if setup:
        lines += [f"GPU slice **{setup.get('slice') or '?'}**: {setup['gpu_slots']} GPU slot(s), {setup['cpus']} CPUs "
                  "(slurm/slices.sh).", ""]
    lines += ["Training speed: median of the logged windows after the first. Concurrent: another GPU item ran during "
              "most of it. GPU memory: this run's peak allocated / reserved, and the most the GPU slice held (all "
              "processes: other trainings, the rollout server) at a logged step.", "",
              "| run | trainable | steps | steps/s | concurrent | data wait | peak alloc / reserved GB | slice GB | wall min |",
              "|---|---|---|---|---|---|---|---|---|"]
    for s in stats:
        params = "-" if s["params"] is None else f"{s['params'] / 1e6:.0f} M"
        wall = "-" if s["wall"] is None else f"{s['wall']:.1f}"
        lines.append(f"| {s['run']} | {params} | {s['steps']} | {s['rate']:.2f} | {_yn(s['concurrent'])} | "
                     f"{s['wait']:.0%} | {s['peak']:.1f} / {s['reserved']:.1f} | "
                     f"{s['device']:.1f} of {s['device_total']:.0f} | {wall} |")
    lines += ["", job_memory_summary()]
    evals = rollout_stats()
    if evals:
        lines.append(f"Rollouts: {len(evals)} task evaluations, mean {statistics.mean(e['ep_s'] for e in evals):.0f} s "
                     f"per episode in one simulator process, {statistics.median(e['workers'] for e in evals):.0f} "
                     "processes in parallel.")
    lines.append("")
    if SCALE == "smoke":
        projection(lines, stats, evals, spans, setup.get("gpu_slots", 2))


def projection(lines: list[str], stats: list[dict], evals: list[dict], spans: dict, gpu_slots: int) -> None:
    """The pilot's time from the smoke test's speeds, on the same slice with the same number of GPU slots.
    Rough: the smoke test's rollouts mostly fail and so run to the step limit, which makes the rollout
    estimate an upper bound."""
    pilot = Recipe()
    if not stats or not evals:
        lines += ["Projection: not enough measurements yet.", ""]
        return

    def rate(scope):
        rates = ([s["rate"] for s in stats if s["scope"] == scope and s["concurrent"]]
                 or [s["rate"] for s in stats if s["scope"] == scope])
        return statistics.median(rates) if rates else None

    overheads = [s["wall"] * 60 - s["steps"] / s["rate"] for s in stats if s["wall"]]
    overhead = statistics.median(overheads) if overheads else 300.0
    change_walls = [e - s for k, v in spans.items() if k.startswith("change:") for s, e in v]
    change_s = statistics.median(change_walls) if change_walls else 600.0
    r_def = rate("default")
    r_units = rate("units") or r_def
    n_check, n_budget = len(PILOT_CHECK), len(PILOT_BUDGET_TASKS)
    n_interface = 2 * len(PILOT_FOLLOWUP_TASKS)
    n_stage3 = n_budget * (2 * len(pilot.budgets) + 3) + n_interface  # trainings of a few units or none
    n_stage3 += len(PILOT_FOLLOWUP_TASKS) * pilot.random_draws
    n_frozen = len(PILOT_FOLLOWUP_TASKS) * (2 + pilot.random_draws)  # two pairs and the random ones
    n_stage3 += n_frozen
    n_all = 2 * n_check + len(PILOT_FOLLOWUP_TASKS)  # trainings of all units on one task: stage 2 and frozen/all
    n_speed = (2 * n_budget + n_interface + n_frozen + len(PILOT_FOLLOWUP_TASKS)) * len(pilot.speed_snapshots)
    gpu_s = (overhead * (1 + n_all + n_stage3) + pilot.libero_steps / r_def
             + n_all * pilot.task_steps / r_def + n_stage3 * pilot.task_steps / r_units + n_all * change_s)
    libero_s = overhead + pilot.libero_steps / r_def

    ep_s = statistics.mean(e["ep_s"] for e in evals)
    workers = statistics.median(e["workers"] for e in evals)
    per_task_s = math.ceil(pilot.eval_episodes / workers) * ep_s
    eval_overheads = []
    for k, v in spans.items():
        tasks = [e for e in evals if e["key"] == k]
        if k.startswith("eval:") and tasks:
            eval_overheads.append(sum(e - s for s, e in v) - max(t["wall"] for t in tasks))
    eval_overhead = statistics.median(eval_overheads) if eval_overheads else 180.0
    n_old = sum(len(retention_runs(t)) + len(frozen_runs(t)) for t in PILOT_FOLLOWUP_TASKS)  # rolled out on old tasks
    # floors x2 and the gate, one task learned with all units, snapshots, with a few units, the old tasks
    n_eval_items = 3 + n_all + n_speed + n_stage3 + n_old
    n_eval_tasks = 3 * n_check + n_all + n_speed + n_stage3 + n_old * len(FAMILIAR)
    eval_s = n_eval_items * eval_overhead + n_eval_tasks * per_task_s

    lines += ["### Projected pilot time (from this smoke test)", "",
              f"- Training: {r_def:.2f} steps/s with all units, {r_units:.2f} with a few (concurrent runs where "
              f"measured); {overhead / 60:.1f} min to load per training; {change_s / 60:.1f} min per change measurement.",
              f"- GPU items: {gpu_s / 3600:.1f} h of work, about {gpu_s / 3600 / gpu_slots:.1f} h on {gpu_slots} GPU slot(s); "
              f"LIBERO-GR00T alone takes {libero_s / 3600:.1f} h (everything from it waits for it).",
              f"- Rollouts: {n_eval_tasks} task evaluations x {pilot.eval_episodes} episodes, {per_task_s / 60:.1f} min "
              f"per task with {workers:.0f} simulator processes, plus {eval_overhead / 60:.1f} min per item to load: "
              f"{eval_s / 3600:.1f} h on one rollout slot (an upper bound).",
              f"- Rough total: max(GPU, rollouts) ≈ {max(gpu_s / gpu_slots, eval_s) / 3600:.0f} h, plus waiting between "
              "stages. PLAN.md section 6 lists what to cut if this is too long.", ""]
