"""The pilot's report (PLAN.md section 8): tables, change profiles, the section-7 decision, and timings.

    python -m envfam.report --out <dir>

Writes <dir>/summary.md, <dir>/change_profiles.csv, <dir>/success.csv, <dir>/held_out_loss.csv and, if
matplotlib is installed, <dir>/change_<T>.png and <dir>/budget_<T>.png. Works on a partial run: missing numbers show as "-".
Section 7 (speed, memory and, in the smoke test, the projected pilot time) comes from envfam/timing.py;
sections 8 and 10-13 are the follow-ups (PLAN.md sections 10-14), section 9 the held-out loss curves.
"""

import argparse
import csv
import json
from pathlib import Path
import statistics

from envfam import timing
from envfam.config import BUDGET_TASKS, CHECK, FAMILIAR, FOLLOWUP_TASKS, RECIPE, SCALE
from envfam.plan import (failed_path, frozen_runs, gate, is_done, items, key, random_runs, retention_runs,
                         stage3_runs)
from envfam.runs import STARTS, Run, eval_result
from envfam.units import ranking

NOISE = 0.1  # "clearly different" success rates: about the 95% half-width at 50 episodes
LEARNED = 0.5  # a start learned a task if its all-units run reaches this success (PLAN.md section 7)


# --- Reading results ------------------------------------------------------------------------------------


def sr(run: str, task: str, weights: str = "final") -> float | None:
    r = eval_result(run, weights, task)
    return None if r is None else r["success_rate"]


def fmt(run: str, task: str, weights: str = "final") -> str:
    r = eval_result(run, weights, task)
    if r is None:
        return "-"
    lo, hi = r.get("wilson95", (None, None))
    return f"{r['success_rate']:.2f}" + (f" [{lo:.2f},{hi:.2f}]" if lo is not None else "")


def change(run: str) -> dict | None:
    path = Run(run).change_path
    return json.loads(path.read_text()) if path.exists() else None


def n_for(profile: dict, share: float = 0.8) -> int:
    """How many units hold `share` of the summed change."""
    values = sorted((v["change"] for v in profile["units"].values()), reverse=True)
    total, acc = sum(values), 0.0
    for n, v in enumerate(values, 1):
        acc += v
        if acc >= share * total:
            return n
    return len(values)


def top(profile: dict, k: int) -> list[str]:
    return ranking(profile)[:k]


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else float("nan")


def final_probe(run: Run) -> dict:
    probes = [r["probe"] for r in run.train_log() if "probe" in r]
    return probes[-1] if probes else {}


KIND_LETTER = {"x-text": "t", "x-image": "x", "self": "s"}


def short(unit: str) -> str:
    """dit.block07.self -> d07s, dit.block02.x-image -> d02x, vlm.layer13 -> v13."""
    if unit.startswith("dit."):
        _, block, kind = unit.split(".")
        return f"d{block[-2:]}{KIND_LETTER[kind]}"
    return f"v{unit[-2:]}"


# --- Sections -------------------------------------------------------------------------------------------


def section_status(lines: list[str]) -> None:
    plan = items()
    done = sum(is_done(i) for i in plan)
    failed = [key(i) for i in plan if not is_done(i) and failed_path(i).exists()]
    lines += [f"Scale: **{SCALE}**. Items done: {done} / {len(plan)}." +
              (f" Failed: {', '.join(failed)}." if failed else ""), ""]


def section_libero(lines: list[str]) -> None:
    passed, mean = gate()
    lines += ["## 1. LIBERO-GR00T on its own tasks (gate)", "",
              "| " + " | ".join(FAMILIAR) + " | mean | gate |", "|" + "---|" * (len(FAMILIAR) + 2),
              "| " + " | ".join(fmt("libero", t) for t in FAMILIAR) +
              f" | {'-' if mean is None else f'{mean:.2f}'} | " +
              f"{'-' if passed is None else ('passed' if passed else 'FAILED')} (>= {RECIPE.gate}) |", ""]
    lines += ["## 2. Floors: success on the check tasks before learning them", "",
              "| start | " + " | ".join(CHECK) + " |", "|---|" + "---|" * len(CHECK),
              "| base | " + " | ".join(fmt("base", t, "base") for t in CHECK) + " |",
              "| LIBERO-GR00T | " + " | ".join(fmt("libero", t) for t in CHECK) + " |", ""]


def section_stage2(lines: list[str], rows: list[dict]) -> None:
    snaps = [f"step_{s:06d}" for s in RECIPE.speed_snapshots]
    lines += ["## 3. Stage 2: each check task learned with all units", "",
              f"Success after {RECIPE.task_steps} steps (and at the snapshots, for {', '.join(BUDGET_TASKS)}); "
              "held-out loss at the end.", "",
              "| task | start | " + " | ".join(f"SR @{s}" for s in RECIPE.speed_snapshots) +
              f" | SR @{RECIPE.task_steps} | held-out loss |", "|---|---|" + "---|" * (len(snaps) + 2)]
    for t in CHECK:
        for start in ("base", "libero"):
            run = f"{start}/{t}"
            probe = final_probe(Run(run)).get(f"{t}:held-out")
            lines.append(f"| {t} | {start} | " + " | ".join(fmt(run, t, w) for w in snaps) +
                         f" | {fmt(run, t)} | {'-' if probe is None else f'{probe:.4f}'} |")
            for w in snaps + ["final"]:
                rows.append({"task": t, "run": run, "weights": w, "success_rate": sr(run, t, w)})
    lines.append("")


def section_change(lines: list[str], out: Path) -> dict:
    """Readouts 1-4 of PLAN.md section 4; returns {task: (base profile, libero profile)}."""
    k = max(RECIPE.budgets)
    profiles = {t: (change(f"base/{t}"), change(f"libero/{t}")) for t in CHECK}
    lines += ["## 4. Which units changed (stage 2)", "",
              "change = ||f_after(x) - f_before(x)|| / ||f_before(x)|| on held-out frames, each unit fed the "
              "input it receives before the run. Units: dNN = DiT block NN (t = cross-attention to text, "
              "x = to image, s = self-attention), vNN = LLM layer NN.", "",
              f"| task | units holding 80% (base) | (LIBERO-GR00T) | top {k} base | top {k} LIBERO-GR00T | "
              f"overlap of top {k} (Jaccard) | interface weight change base / LIBERO |", "|---|---|---|---|---|---|---|"]
    with open(out / "change_profiles.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "unit", "change", "weight_change"])
        for t, (b, l) in profiles.items():
            for name, p in ((f"base/{t}", b), (f"libero/{t}", l)):
                for unit, v in (p or {"units": {}})["units"].items():
                    writer.writerow([name, unit, v["change"], v["weight_change"]])
            if b and l:
                lines.append(f"| {t} | {n_for(b)} | {n_for(l)} | {' '.join(map(short, top(b, k)))} | "
                             f"{' '.join(map(short, top(l, k)))} | {jaccard(top(b, k), top(l, k)):.2f} | "
                             f"{b['interface_weight_change']:.3f} / {l['interface_weight_change']:.3f} |")
            else:
                lines.append(f"| {t} | - | - | - | - | - | - |")
    lines.append("")
    done = {t: p for t, p in profiles.items() if p[0] and p[1]}
    if done:
        env = {t: [short(u) for u in top(b, k) if u not in top(l, k)] for t, (b, l) in done.items()}
        task = {t: [short(u) for u in top(b, k) if u in top(l, k)] for t, (b, l) in done.items()}
        lines += [f"**Environment-layer candidates** (in base's top {k}, not LIBERO-GR00T's): " +
                  "; ".join(f"{t}: {' '.join(v) or '-'}" for t, v in env.items()) + "  ",
                  f"**Task-layer candidates** (in both top {k}): " +
                  "; ".join(f"{t}: {' '.join(v) or '-'}" for t, v in task.items()), ""]
        for start, idx in (("base", 0), ("LIBERO-GR00T", 1)):
            tops = [top(p[idx], k) for p in done.values()]
            pairs = [jaccard(a, b) for i, a in enumerate(tops) for b in tops[i + 1:]]
            if pairs:
                lines.append(f"- Agreement of the top {k} across tasks, {start}: mean pairwise Jaccard "
                             f"{statistics.mean(pairs):.2f} over {len(tops)} tasks")
        lines.append("")
    _plot_profiles(done, out)
    return profiles


def section_stage3(lines: list[str], rows: list[dict], out: Path) -> list[dict]:
    k2 = RECIPE.control_k
    cols = [("all", None)] + [(f"top {k}", f"top{k}") for k in sorted(RECIPE.budgets, reverse=True)]
    cols += [(f"swap {k2}", f"swap{k2}"), (f"random {k2}", f"rand{k2}")]
    lines += ["## 5. Stage 3: retraining with only a few units", "",
              "Success after retraining with only the top-k units of the start's own ranking (plus the "
              "interface); swap = the other start's top units; random = units drawn at random.", "",
              "| task | start | " + " | ".join(c for c, _ in cols) + " |", "|---|---|" + "---|" * len(cols)]
    verdicts = []
    for t in BUDGET_TASKS:
        for start in ("base", "libero"):
            cells = []
            for _, suffix in cols:
                run = f"{start}/{t}" + (f"/{suffix}" if suffix else "")
                if suffix and suffix.startswith("rand") and start == "base":
                    cells.append("")
                    continue
                cells.append(fmt(run, t))
                if suffix:
                    rows.append({"task": t, "run": run, "weights": "final", "success_rate": sr(run, t)})
            lines.append(f"| {t} | {start} | " + " | ".join(cells) + " |")
        verdicts.append(_task_verdict(t))
    lines.append("")
    _plot_budgets(out)
    return verdicts


def _task_verdict(t: str) -> dict:
    k2 = RECIPE.control_k
    v = {"task": t, "L_all": sr(f"libero/{t}", t), "L2": sr(f"libero/{t}/top{k2}", t), "B_all": sr(f"base/{t}", t),
         "B2": sr(f"base/{t}/top{k2}", t), "R2": sr(f"libero/{t}/rand{k2}", t)}
    b, l = change(f"base/{t}"), change(f"libero/{t}")
    v["n80"] = (n_for(b), n_for(l)) if b and l else None
    if None in (v["L_all"], v["L2"], v["B_all"], v["B2"], v["R2"]):
        v["complete"] = False
        return v
    v["complete"] = True
    # A task that all 36 units did not learn says nothing about 2 units: 0.00 is "within 0.1" of 0.00.
    v["learned"] = min(v["L_all"], v["B_all"]) >= LEARNED
    v["libero_ok"] = within(v["L2"], v["L_all"])
    v["base_ok"] = within(v["B2"], v["B_all"])
    v["random_below"] = v["R2"] < v["L2"] - NOISE
    v["concentrated"] = v["n80"] is not None and v["n80"][1] < v["n80"][0]
    return v


def section_decision(lines: list[str], verdicts: list[dict]) -> None:
    lines += ["## 6. Decision (PLAN.md section 7)", "",
              f"Per task: LIBERO-GR00T at top {RECIPE.control_k} within {NOISE} of its all-units success; base at "
              f"top {RECIPE.control_k} more than {NOISE} below its own; random more than {NOISE} below "
              f"LIBERO-GR00T's top {RECIPE.control_k}; fewer units hold 80% of the change from LIBERO-GR00T. A task is "
              f"judged only if both starts learned it with all units (success >= {LEARNED}).", "",
              "| task | LIBERO top-k works | base top-k works | random clearly worse | more concentrated |",
              "|---|---|---|---|---|"]
    yn = {True: "yes", False: "no", None: "-"}
    for v in verdicts:
        if v["complete"] and not v["learned"]:
            lines.append(f"| {v['task']} | not judged: all-units success {v['B_all']:.2f} from base, "
                         f"{v['L_all']:.2f} from LIBERO-GR00T | | | |")
        elif v["complete"]:
            lines.append(f"| {v['task']} | {yn[v['libero_ok']]} | {yn[v['base_ok']]} | {yn[v['random_below']]} | "
                         f"{yn[v['concentrated']]} |")
        else:
            lines.append(f"| {v['task']} | - | - | - | - |")
    done = [v for v in verdicts if v["complete"]]
    need = 2 if len(BUDGET_TASKS) >= 3 else len(BUDGET_TASKS)
    lines.append("")
    if len(done) < len(verdicts):
        lines += [f"Not decided: {len(verdicts) - len(done)} task(s) incomplete.", ""]
        return
    judged = [v for v in done if v["learned"]]
    if len(judged) < need:
        lines += [f"**Not decided**: both starts learned only {len(judged)} of {len(done)} task(s) with all units, and "
                  f"the decision needs {need}. Next: train the all-units runs longer before reading the budgets.", ""]
        return

    def count(pred):
        return sum(bool(pred(v)) for v in judged)

    # Every condition must hold on the same task, on at least `need` tasks (PLAN.md section 7).
    if count(lambda v: v["libero_ok"] and not v["base_ok"] and v["random_below"] and v["concentrated"]) >= need:
        outcome = "**Supported**: familiarisation shrinks what a task needs, into specific units. Next: scale up."
    elif count(lambda v: v["libero_ok"] and not v["base_ok"] and not v["random_below"]) >= need:
        outcome = ("**Tasks become easy, but not in specific units**: LIBERO-GR00T learns with random units too. "
                   "Next: low-budget adapters rather than a fixed unit set.")
    elif count(lambda v: v["libero_ok"] and v["base_ok"]) >= need:
        outcome = "**Budget too coarse**: both starts learn with few units. Next: top 1, or low-rank changes."
    elif count(lambda v: not v["libero_ok"] and not v["base_ok"]) >= need:
        outcome = (f"**Both fail at top {RECIPE.control_k}**: rerun those runs at 3x the learning rate; read the "
                   f"top-{max(RECIPE.budgets)} column.")
    else:
        outcome = "**No clear pattern** across the tasks: read the tables; consider a second seed."
    lines += [outcome, ""]


def within(few: float, full: float) -> bool:
    """Whether a restricted run does as well as its all-units run: at most NOISE below it."""
    return few >= full - NOISE - 1e-9  # 1e-9: 0.96 - 0.1 and 0.86 must compare as equal


def section_interface(lines: list[str], rows: list[dict]) -> None:
    """The interface-only runs beside the all-units ones, read by the rule of PLAN.md section 10."""
    snaps = [f"step_{s:06d}" for s in RECIPE.speed_snapshots]
    k2 = RECIPE.control_k
    lines += ["## 8. Follow-up: training only the interface (PLAN.md section 10)", "",
              "No unit trains: only the state/action encoders and decoder, the position embedding, the VL layer norm "
              "and the DiT's timestep encoder and output layers.", "",
              "| task | start | trained | " + " | ".join(f"SR @{s}" for s in RECIPE.speed_snapshots) +
              f" | SR @{RECIPE.task_steps} |", "|---|---|---|" + "---|" * (len(snaps) + 1)]
    results = {}
    for t in FOLLOWUP_TASKS:
        for start in STARTS:
            for label, run in (("all units", f"{start}/{t}"), (f"top {k2}", f"{start}/{t}/top{k2}"),
                               ("interface only", f"{start}/{t}/interface")):
                # the top-k runs kept no snapshots
                cells = ["" if label.startswith("top") else fmt(run, t, w) for w in snaps] + [fmt(run, t)]
                lines.append(f"| {t} | {start} | {label} | " + " | ".join(cells) + " |")
            for w in snaps + ["final"]:
                rows.append({"task": t, "run": f"{start}/{t}/interface", "weights": w,
                             "success_rate": sr(f"{start}/{t}/interface", t, w)})
            full, alone = sr(f"{start}/{t}", t), sr(f"{start}/{t}/interface", t)
            if full is None or alone is None:
                results[t, start] = None
            elif full < LEARNED:
                results[t, start] = "not judged"
            else:
                results[t, start] = "works" if within(alone, full) else "fails"
    lines += ["", f"Works: at {RECIPE.task_steps} steps, at most {NOISE} below the same start's all-units success.", ""]
    lines += [f"- {t}: " + ", ".join(f"from {start} {results[t, start] or 'not finished'}" for start in STARTS)
              for t in FOLLOWUP_TASKS]
    lines += ["", interface_outcome(results), ""]


def interface_outcome(results: dict) -> str:
    """The reading of {(task, start): works / fails / not judged / None}; every task must agree."""
    if None in results.values():
        return "Not decided: not all runs are finished."
    if "not judged" in results.values():
        return "**Not decided**: an all-units run did not learn its task."
    patterns = {(results[t, "base"], results[t, "libero"]) for t, _ in results}
    if len(patterns) > 1:
        return "**Mixed**: the tasks disagree; read the table."
    return {
        ("fails", "works"): "**Supported**: once the environment is known, no unit has to change to learn the task.",
        ("works", "works"): "**Units barely needed**: the interface alone is enough from either start, so which units "
                            "change says little about what the task needs.",
        ("fails", "fails"): "**Units needed, from either start**: the pilot's 2-unit runs did need their units, "
                            "though which ones hardly mattered. Next: compare budgets at fewer steps.",
        ("works", "fails"): "**Unexpected**: the interface alone is enough from base but not from LIBERO-GR00T.",
    }[patterns.pop()]


def section_loss(lines: list[str], out: Path) -> None:
    """Held-out loss during training of every run on the budget tasks; the full curves go to a CSV."""
    shown = [0, *RECIPE.speed_snapshots, RECIPE.task_steps]
    lines += ["## 9. Held-out loss during training", "",
              f"Flow-matching loss on {RECIPE.probe_frames} fixed frames of the task's held-out demos (fixed noise). "
              "Compare it between runs on the same task only; a lower loss need not mean a higher success rate.", "",
              "| task | start | trained | " + " | ".join(f"@{s}" for s in shown) + " | lowest (step) |",
              "|---|---|---|" + "---|" * (len(shown) + 1)]
    with open(out / "held_out_loss.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "step", "held_out_loss"])
        for t in BUDGET_TASKS:
            names = [f"{start}/{t}" for start in STARTS] + stage3_runs(t)
            if t in FOLLOWUP_TASKS:
                names += [f"{start}/{t}/interface" for start in STARTS] + random_runs(t) + frozen_runs(t)
            for run in sorted(names, key=lambda n: STARTS.index(n.split("/")[0])):  # stable: by start
                curve = {r["step"]: r["probe"][f"{t}:held-out"] for r in Run(run).train_log()
                         if f"{t}:held-out" in r.get("probe", {})}
                if not curve:
                    continue
                writer.writerows([run, step, loss] for step, loss in sorted(curve.items()))
                best = min(curve, key=curve.get)
                label = run.split("/", 2)[2] if run.count("/") >= 2 else "all units"
                lines.append(f"| {t} | {run.split('/')[0]} | {label} | " +
                             " | ".join(f"{curve[s]:.3f}" if s in curve else "-" for s in shown) +
                             f" | {curve[best]:.3f} ({best}) |")
    lines.append("")


def trained_units(run: str) -> str:
    path = Run(run).dir / "run.json"
    chosen = json.loads(path.read_text()).get("units") if path.exists() else None
    return " ".join(map(short, chosen)) if chosen else "-"


def section_random(lines: list[str], rows: list[dict]) -> None:
    """Base with random units beside base's own and LIBERO-GR00T's top units, read by PLAN.md section 11."""
    k = RECIPE.control_k
    lines += ["## 10. Follow-up: base with random units (PLAN.md section 11)", "",
              f"Success at {RECIPE.task_steps} steps of base trained with {k} units (plus the interface).", "",
              "| task | pair | units | success |", "|---|---|---|---|"]
    readings = []
    for t in FOLLOWUP_TASKS:
        own, swapped, drawn = f"base/{t}/top{k}", f"base/{t}/swap{k}", random_runs(t)
        named = [("base's top", own), ("LIBERO-GR00T's top", swapped)]
        named += [(f"random {n}", run) for n, run in enumerate(drawn, 1)]
        lines += [f"| {t} | {label} | {trained_units(run)} | {fmt(run, t)} |" for label, run in named]
        rows += [{"task": t, "run": run, "weights": "final", "success_rate": sr(run, t)} for run in drawn]
        readings.append(f"- {t}: " + random_reading(sr(own, t), sr(swapped, t), [sr(run, t) for run in drawn]))
    lines += ["", f"Better or worse: more than {NOISE} apart, against the mean of the random pairs.", "", *readings, ""]


def random_reading(own: float | None, swapped: float | None, drawn: list[float | None]) -> str:
    """One task's reading: is LIBERO-GR00T's pair better than random, is base's pair worse, both or neither?"""
    if None in (own, swapped, *drawn):
        return "not finished."
    mean = statistics.mean(drawn)
    found = []
    if not within(mean, swapped):
        found.append("**LIBERO-GR00T's pair is better than random**")
    if not within(own, mean):
        found.append("**base's pair is worse than random**")
    return (f"random pairs {mean:.2f} on average ({min(drawn):.2f} to {max(drawn):.2f}), base's {own:.2f}, "
            f"LIBERO-GR00T's {swapped:.2f}: {' and '.join(found) or 'no clear difference'}.")


# The ways LIBERO-GR00T learned a task, by the last part of the run's name ("": all units).
def way(run: str) -> str:
    k = RECIPE.control_k
    last = run.split("/", 2)[2].removeprefix("frozen/") if run.count("/") >= 2 else "all"
    named = {"all": "all units", "interface": "interface only", f"top{k}": "LIBERO-GR00T's pair", f"swap{k}": "base's pair"}
    return named.get(last) or f"random pair {Run(run).draw + 1}"


def section_retention(lines: list[str], rows: list[dict]) -> None:
    """LIBERO-GR00T's old tasks after it learned a new one in different ways, read by PLAN.md section 12."""
    old_tasks_section(lines, rows, "## 11. Follow-up: what learning a new task costs the old ones (PLAN.md section 12)",
                      "The interface trained in all of these runs.", retention_runs, frozen=False)


def section_frozen_retention(lines: list[str], rows: list[dict]) -> None:
    """The same for the runs with the interface frozen (section 12), read by PLAN.md section 14."""
    old_tasks_section(lines, rows, "## 13. Follow-up: what the pairs alone cost the old ones (PLAN.md section 14)",
                      "The interface was frozen in all of these runs, so only the named units changed.", frozen_runs,
                      frozen=True)


def old_tasks_section(lines: list[str], rows: list[dict], title: str, note: str, runs_of, frozen: bool) -> None:
    """A table of LIBERO-GR00T's success on its own five tasks after learning each new task in each way, and the
    reading: LIBERO-GR00T's pair against the random pair(s), by mean success on the old tasks."""
    lines += [title, "", f"Success of LIBERO-GR00T on its own five tasks before and after it learned a new one for "
              f"{RECIPE.task_steps} steps. {note}", "",
              "| learned | trained | units | " + " | ".join(f"old {o}" for o in FAMILIAR) + " | old mean | new task |",
              "|---|---|---|" + "---|" * (len(FAMILIAR) + 2)]

    def rates(run: str) -> tuple[list, float | None]:
        r = [sr(run, o) for o in FAMILIAR]
        return r, None if None in r else statistics.mean(r)

    def cells(run: str) -> str:
        r, mean = rates(run)
        return " | ".join("-" if x is None else f"{x:.2f}" for x in [*r, mean])

    lines.append(f"| nothing | - | - | {cells('libero')} | - |")
    verdicts, readings = {}, []
    for t in FOLLOWUP_TASKS:
        means = {}
        for run in runs_of(t):
            r, means[way(run)] = rates(run)
            chosen = "all" if Run(run).budget is None else trained_units(run)
            lines.append(f"| {t} | {way(run)} | {chosen} | {cells(run)} | {fmt(run, t)} |")
            rows += [{"task": o, "run": run, "weights": "final", "success_rate": x} for o, x in zip(FAMILIAR, r)]
        drawn = [m for name, m in means.items() if name.startswith("random pair")]
        pair = means["LIBERO-GR00T's pair"]
        verdicts[t] = retention_verdict(pair, drawn)
        against = "the random pair" if len(drawn) == 1 else f"the {len(drawn)} random pairs on average"
        detail = "" if None in (pair, *drawn) else f" ({pair:.2f} against {statistics.mean(drawn):.2f})"
        readings.append(f"- {t}: LIBERO-GR00T's pair " + (
            "not finished." if verdicts[t] is None else
            f"{verdicts[t]}." if verdicts[t].startswith("and") else f"{verdicts[t]} {against}{detail}."))
    if frozen:
        readings.append("- Random pairs with an LLM layer, as large as LIBERO-GR00T's pair: " + (", ".join(
            f"{t} {way(run)} {statistics.mean(rates(run)[0]):.2f}" for t in FOLLOWUP_TASKS for run in runs_of(t)
            if "random" in way(run) and "v" in trained_units(run).replace("-", "") and rates(run)[1] is not None)
            or "none, or not finished"))
    lines += ["", f"More or less: more than {NOISE} apart in the mean over the old tasks.", "", *readings, "",
              retention_outcome(verdicts, frozen), ""]


def retention_verdict(pair: float | None, drawn: float | list | None) -> str | None:
    """LIBERO-GR00T's pair against the random pair(s), by mean success on the old tasks: drawn is one random pair's
    mean or a list of them (compared with their average)."""
    drawn = drawn if isinstance(drawn, list) else [drawn]
    if pair is None or not drawn or None in drawn:
        return None
    if max(pair, *drawn) < NOISE:
        return "and the random pairs all lost the old tasks" if len(drawn) > 1 else "and the random pair both lost the old tasks"
    mean = statistics.mean(drawn)
    if not within(mean, pair):
        return "keeps more than"
    return "keeps as much as" if within(pair, mean) else "keeps less than"


def retention_outcome(verdicts: dict, frozen: bool = False) -> str:
    found = set(verdicts.values())
    if None in found:
        return "Not decided: not all rollouts are finished."
    if len(found) > 1:
        return "**Mixed**: the new tasks disagree; read the table."
    outcome = found.pop()
    if outcome.startswith("and"):
        return ("**Everything forgotten** with every pair, even with the interface frozen: two units are enough to "
                "overwrite the old tasks. Continual learning needs replay (or another way to protect them)." if frozen else
                "**Everything forgotten** with either pair, so the pairs cannot be compared. Continual learning needs a "
                "frozen interface, replay, or both.")
    return {
        "keeps more than": "**Supported**: learning in LIBERO-GR00T's pair costs the old tasks less than in random pairs.",
        "keeps less than": "**Opposite**: learning in LIBERO-GR00T's pair costs the old tasks more than in random pairs, "
                           "as if they share those units. Protect these units rather than train them.",
        "keeps as much as": "**No difference**: which pair learns the new task does not change what the old ones lose.",
    }[outcome]


def section_frozen(lines: list[str], rows: list[dict]) -> None:
    """LIBERO-GR00T learning with its interface frozen, read by PLAN.md section 13."""
    k = RECIPE.control_k
    snaps = [f"step_{s:06d}" for s in RECIPE.speed_snapshots]
    lines += ["## 12. Follow-up: pairs without the interface's help (PLAN.md section 13)", "",
              "LIBERO-GR00T learns the task with its interface frozen, so only the named units train. Last column: the "
              "same units with the interface training too (sections 3 and 5).", "",
              "| task | trained | units | " + " | ".join(f"SR @{s}" for s in RECIPE.speed_snapshots) +
              f" | SR @{RECIPE.task_steps} | @{RECIPE.task_steps}, interface trained |",
              "|---|---|---|" + "---|" * (len(snaps) + 2)]
    readings, better = [], {}
    for t in FOLLOWUP_TASKS:
        runs = frozen_runs(t)
        whole, own, swapped, drawn = runs[0], f"libero/{t}/frozen/swap{k}", f"libero/{t}/frozen/top{k}", runs[3:]
        free = {run: run.replace("/frozen/all", "").replace("/frozen", "") for run in runs}
        for run in runs:
            chosen = "all" if run == whole else trained_units(run)
            lines.append(f"| {t} | {way(run)} | {chosen} | " + " | ".join(fmt(run, t, w) for w in snaps) +
                         f" | {fmt(run, t)} | {fmt(free[run], t)} |")
            rows += [{"task": t, "run": run, "weights": w, "success_rate": sr(run, t, w)} for w in [*snaps, "final"]]
        for w, step in [*zip(snaps, RECIPE.speed_snapshots), ("final", RECIPE.task_steps)]:
            readings.append(f"- {t} at {step}: " + random_reading(sr(own, t, w), sr(swapped, t, w), [sr(r, t, w) for r in drawn]))
        pairs = [own, swapped, drawn[0]]  # the pairs that also ran with the interface training
        spread = [[sr(r, t) for r in pairs], [sr(free[r], t) for r in pairs]]
        if None not in spread[0] + spread[1]:
            readings.append(f"- {t}, gap between the best and the worst of the same three pairs: "
                            f"{max(spread[0]) - min(spread[0]):.2f} without the interface, "
                            f"{max(spread[1]) - min(spread[1]):.2f} with it")
        with_i, without = change(f"libero/{t}"), change(whole)
        if with_i and without:
            n = max(RECIPE.budgets)
            readings.append(f"- {t}, units that change most (top {n}): without the interface {' '.join(map(short, top(without, n)))}; "
                            f"with it {' '.join(map(short, top(with_i, n)))} (Jaccard {jaccard(top(without, n), top(with_i, n)):.2f})")
        better[t] = frozen_verdict(sr(whole, t), sr(swapped, t), [sr(r, t) for r in drawn])
    lines += ["", f"Better or worse: more than {NOISE} apart, against the mean of the random pairs. "
              f"Step {RECIPE.task_steps} decides.", "", *readings, "", frozen_outcome(better), ""]


def frozen_verdict(whole: float | None, pair: float | None, drawn: list[float | None]) -> str | None:
    """Whether LIBERO-GR00T's pair beats the random pairs when only units train (None: not finished)."""
    if None in (whole, pair, *drawn):
        return None
    if whole < LEARNED:
        return "not judged"
    mean = statistics.mean(drawn)
    return "better" if not within(mean, pair) else "same" if within(pair, mean) else "worse"


def frozen_outcome(verdicts: dict) -> str:
    if None in verdicts.values():
        return "Not decided: not all runs are finished."
    if "not judged" in verdicts.values():
        return ("**Not decided**: without the interface not even all units learned " +
                ", ".join(t for t, v in verdicts.items() if v == "not judged") + ".")
    if set(verdicts.values()) == {"better"}:
        return "**Supported**: without the interface's help, LIBERO-GR00T's pair beats random pairs on every task."
    if "better" in verdicts.values():
        return ("**Partly supported**: LIBERO-GR00T's pair beats random pairs on " +
                ", ".join(t for t, v in verdicts.items() if v == "better") + " only.")
    return "**Not supported**: even without the interface's help, LIBERO-GR00T's pair is no better than random pairs."


# --- Figures (optional) ---------------------------------------------------------------------------------


def _plot_profiles(done: dict, out: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    for t, (b, l) in done.items():
        names = list(b["units"])
        fig, ax = plt.subplots(figsize=(12, 3.5))
        x = range(len(names))
        ax.bar([i - 0.2 for i in x], [b["units"][u]["change"] for u in names], 0.4, label="from base")
        ax.bar([i + 0.2 for i in x], [l["units"][u]["change"] for u in names], 0.4, label="from LIBERO-GR00T")
        ax.set_xticks(list(x), [short(u) for u in names], rotation=90, fontsize=7)
        ax.set_ylabel("relative output change")
        ax.set_title(f"Task {t}: how much each unit changed")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f"change_{t}.png", dpi=120)
        plt.close(fig)


def _plot_budgets(out: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    first = change(f"base/{BUDGET_TASKS[0]}")
    n_all = len(first["units"]) if first else 36
    budgets = sorted(RECIPE.budgets) + [n_all]
    for t in BUDGET_TASKS:
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        for start, label in (("base", "from base"), ("libero", "from LIBERO-GR00T")):
            ys = [sr(f"{start}/{t}/top{k}", t) for k in sorted(RECIPE.budgets)] + [sr(f"{start}/{t}", t)]
            pts = [(k, y) for k, y in zip(budgets, ys) if y is not None]
            if pts:
                ax.plot(*zip(*pts), marker="o", label=label)
        r = sr(f"libero/{t}/rand{RECIPE.control_k}", t)
        if r is not None:
            ax.scatter([RECIPE.control_k], [r], marker="x", color="k", label="LIBERO-GR00T, random units")
        ax.set_xscale("log", base=2)
        ax.set_xticks(budgets, [str(b) for b in budgets])
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("trainable units")
        ax.set_ylabel("success rate")
        ax.set_title(f"Task {t}")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f"budget_{t}.png", dpi=120)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# env-fam pilot report", ""]
    rows = []
    section_status(lines)
    section_libero(lines)
    section_stage2(lines, rows)
    section_change(lines, out)
    verdicts = section_stage3(lines, rows, out)
    section_decision(lines, verdicts)
    timing.section(lines)
    section_interface(lines, rows)
    section_loss(lines, out)
    section_random(lines, rows)
    section_retention(lines, rows)
    section_frozen(lines, rows)
    section_frozen_retention(lines, rows)
    with open(out / "success.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["task", "run", "weights", "success_rate"])
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"report: {out / 'summary.md'}")


if __name__ == "__main__":
    main()
