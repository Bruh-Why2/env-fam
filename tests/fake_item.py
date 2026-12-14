"""Stand-in for an item's real command in tests/test_plan_worker.py: writes the outputs the item would write.

    python tests/fake_item.py <kind> <run> [<weights> <tasks>]

Change profiles are made up so that LIBERO-GR00T's changes concentrate in a few units; success rates
follow the "supported" outcome of PLAN.md section 7. EF_FAKE_FAIL=<item key> makes that item fail.
"""

import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_layout import default_units  # noqa: E402  (no torch: these processes must start fast)
from envfam.runs import Run, eval_dir  # noqa: E402  (EF_RUNS_DIR is inherited from the test)

kind, run = sys.argv[1], sys.argv[2]
if os.environ.get("EF_FAKE_FAIL") == f"{kind}:{run}":
    sys.exit(3)
units = default_units()

if kind == "train":
    r = Run(run)
    r.dir.mkdir(parents=True, exist_ok=True)
    for s in r.save_at:
        r.weights_path(f"step_{s:06d}").write_text("")
    r.write_json("run.json", {"run": run})
    r.weights_path().write_text("")
elif kind == "change":
    r = Run(run)
    libero = r.start == "libero"
    # base: change spread over all units; libero: concentrated in units 3 and 5
    values = {u: (1.0 if i in (3, 5) else 0.02) if libero else 0.5 + 0.01 * i for i, u in enumerate(units)}
    r.write_json("change.json", {"interface_weight_change": 0.1,
                                 "units": {u: {"change": v, "weight_change": v} for u, v in values.items()}})
else:
    weights, tasks = sys.argv[3], sys.argv[4].split(",")
    out = eval_dir(run, weights)
    out.mkdir(parents=True, exist_ok=True)
    parts = run.split("/")
    sr = 0.9
    if parts[0] == "libero" and len(parts) > 1 and tasks[0] in "ABDEJ":  # the old tasks after learning a new one
        sr = {"top2": 0.8, "rand2": 0.4}.get(parts[-1], 0.5)
    elif "frozen" in parts:
        sr = {"all": 0.9, "top2": 0.86, "swap2": 0.5}.get(parts[-1], 0.3)
    elif run == "base":
        sr = 0.0
    elif run == "libero" and tasks[0] not in "ABDEJ":
        sr = 0.02
    elif len(parts) == 3:  # stage 3
        start, budget = parts[0], parts[2]
        if budget.startswith("rand"):
            sr = 0.2
        elif start == "libero":
            sr = 0.88
        else:
            sr = 0.85 if budget == "top8" else 0.3
    for t in tasks:
        eps = [{"init_index": i, "success": i < round(sr * 50), "steps": 100, "seconds": 30.0} for i in range(50)]
        (out / f"{t}.json").write_text(json.dumps({"task": t, "success_rate": sr, "wilson95": [sr - 0.1, sr + 0.1],
                                                    "episodes": eps, "sim_workers": 20, "wall_s_since_start": 90.0}))
