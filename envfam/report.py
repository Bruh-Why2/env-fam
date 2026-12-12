"""The pilot's report (PLAN.md section 8): tables, change profiles, the section-7 decision, and timings.

    python -m envfam.report --out <dir>

Writes <dir>/summary.md, <dir>/change_profiles.csv, <dir>/success.csv and, if matplotlib is installed,
<dir>/change_<T>.png and <dir>/budget_<T>.png. Works on a partial run: missing numbers show as "-".
Section 7 (speed, memory and, in the smoke test, the projected pilot time) comes from envfam/timing.py.
"""

import argparse
import csv
import json
from pathlib import Path
import statistics

from envfam import timing
from envfam.config import BUDGET_TASKS, CHECK, FAMILIAR, RECIPE, SCALE
from envfam.plan import failed_path, gate, is_done, items, key
from envfam.runs import Run, eval_result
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
    v["libero_ok"] = v["L2"] >= v["L_all"] - NOISE
    v["base_ok"] = v["B2"] >= v["B_all"] - NOISE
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
    with open(out / "success.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["task", "run", "weights", "success_rate"])
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"report: {out / 'summary.md'}")


if __name__ == "__main__":
    main()
