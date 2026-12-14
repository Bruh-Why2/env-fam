"""The runs of the pilot, by name, and where their files live.

    libero              stage 1: LIBERO-GR00T, base trained on FAMILIAR together (default scope)
    <start>/<T>         stage 2: check task T learned from <start> (base or libero), default scope
    <start>/<T>/top<k>  stage 3: T from <start>, only the top-k units of <start>/<T>'s change trainable
    <start>/<T>/swap<k> control: T from <start>, the top-k units of the OTHER start's <other>/<T>
    <start>/<T>/rand<k> control: T from <start>, k units drawn at random (fixed seed per task and k)
    <start>/<T>/rand<k>b   the same with the second draw of k units (c: the third, ...; PLAN.md section 11)
    <start>/<T>/interface  follow-up (PLAN.md section 10): T from <start>, the interface alone, no unit trainable
    libero/<T>/frozen/<which>  follow-up (PLAN.md section 13): the interface frozen, only units train; <which> is
                        all (every unit) or top<k>, swap<k>, rand<k>, rand<k>b, ... as above

Files of a run, under RUNS_DIR/<name>/:
    weights.safetensors       final weights (its trained parameters only); its existence marks the run done
    step_NNNNNN.safetensors   snapshots
    resume.pt                 resume checkpoint (deleted when the run is done)
    run.json                  what was trained: start, tasks, units, steps, parameter counts, commit, job
    train_log.jsonl           loss, learning rate, steps/s, data wait, GPU memory; held-out probe losses
    change.json               (stage-2 and frozen/all runs) each unit's change, envfam/change.py
    eval/<weights>/<T>.json   rollouts of task T with those weights (envfam/eval)
The base model's rollouts are under RUNS_DIR/base/eval/base/. Which units a stage-3 run trains is decided by
envfam/units.py (choose_units).
"""

from dataclasses import dataclass
import json
from pathlib import Path
import re

from envfam.config import BUDGET_TASKS, CHECK, FAMILIAR, RECIPE, RUNS_DIR

STARTS = ("base", "libero")
_NAME = re.compile(r"^(?P<start>base|libero)/(?P<task>[A-J])(?P<frozen>/frozen)?"
                   r"(?:/(?:(?P<kind>top|swap|rand)(?P<k>\d+)(?P<draw>[b-z])?|(?P<whole>all|interface)))?$")


def other(start: str) -> str:
    return "libero" if start == "base" else "base"


@dataclass(frozen=True)
class Run:
    name: str

    def __post_init__(self):
        if self.name != "libero" and not self._valid():
            raise ValueError(f"not a run of the pilot: {self.name!r}")

    def _valid(self) -> bool:
        m = _NAME.match(self.name)
        if not m or m["task"] not in CHECK or int(m["k"] or 1) < 1 or (m["draw"] and m["kind"] != "rand"):
            return False
        if m["frozen"]:  # LIBERO-GR00T only: base's interface has not learned this robot's actions
            return m["start"] == "libero" and bool(m["kind"] or m["whole"] == "all")
        return m["whole"] != "all"  # without /frozen, all units is <start>/<T> itself

    # --- What the run is ---

    def _part(self, name: str) -> str | None:
        return _NAME.match(self.name)[name] if self.name != "libero" else None

    @property
    def start(self) -> str:
        """Where it starts: "base" (LIBERO-GR00T starts there too) or "libero"."""
        return self._part("start") or "base"

    @property
    def tasks(self) -> tuple[str, ...]:
        return FAMILIAR if self.name == "libero" else (self._part("task"),)

    @property
    def task(self) -> str:
        return self.tasks[0]

    @property
    def budget(self) -> tuple[str, int] | None:
        """(kind, k) of a run that trains only k units (kind top / swap / rand, or interface with k = 0), None
        if every unit trains."""
        if self._part("whole") == "interface":
            return ("interface", 0)
        return (self._part("kind"), int(self._part("k"))) if self._part("kind") else None

    @property
    def interface_frozen(self) -> bool:
        return self._part("frozen") is not None

    @property
    def draw(self) -> int:
        """Which draw of random units a rand run trains: rand2 -> 0, rand2b -> 1, rand2c -> 2."""
        letter = self._part("draw")
        return ord(letter) - ord("a") if letter else 0

    @property
    def stage(self) -> int:
        return 1 if self.name == "libero" else 3 if self.budget or self.interface_frozen else 2

    @property
    def has_change_profile(self) -> bool:
        """Whether envfam/change.py can measure it: it learned one task and trained every unit."""
        return self.name != "libero" and self.budget is None

    @property
    def steps(self) -> int:
        return RECIPE.libero_steps if self.name == "libero" else RECIPE.task_steps

    @property
    def save_at(self) -> tuple[int, ...]:
        if self.name == "libero":
            return RECIPE.libero_save_at
        # Learning-speed snapshots: only the runs whose snapshots are rolled out (plan.py).
        rolled_out = ((self.stage == 2 and self.task in BUDGET_TASKS) or self.budget == ("interface", 0)
                      or self.interface_frozen)
        return RECIPE.speed_snapshots if rolled_out else ()

    @property
    def start_run(self) -> "Run | None":
        return Run("libero") if self.start == "libero" else None

    @property
    def ranking_run(self) -> "Run | None":
        """The stage-2 run whose change profile picks a stage-3 run's units (None for rand, interface and default)."""
        if not self.budget or self.budget[0] in ("rand", "interface"):
            return None
        source = self.start if self.budget[0] == "top" else other(self.start)
        return Run(f"{source}/{self.task}")

    # --- Files ---

    @property
    def dir(self) -> Path:
        return RUNS_DIR / self.name

    def weights_path(self, weights: str = "final") -> Path:
        return self.dir / ("weights.safetensors" if weights == "final" else f"{weights}.safetensors")

    @property
    def done(self) -> bool:
        return self.weights_path().exists()

    def weight_files(self, weights: str = "final") -> list[Path]:
        """The files that make this run's model on top of the base checkpoint, in order."""
        start = self.start_run.weight_files() if self.start_run else []
        return start + [self.weights_path(weights)]

    @property
    def change_path(self) -> Path:
        return self.dir / "change.json"

    def read_json(self, name: str) -> dict:
        return json.loads((self.dir / name).read_text())

    def train_log(self) -> list[dict]:
        path = self.dir / "train_log.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def write_json(self, name: str, data: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.dir / f"{name}.tmp"
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        tmp.replace(self.dir / name)

    def __str__(self) -> str:
        return self.name


def eval_dir(run: str, weights: str) -> Path:
    """Rollout results of a run ("base" = the base model, weights "base")."""
    return RUNS_DIR / run / "eval" / weights


def eval_result(run: str, weights: str, task: str) -> dict | None:
    """One task's rollout results (envfam/eval/libero_client.py), or None if not evaluated yet."""
    path = eval_dir(run, weights) / f"{task}.json"
    return json.loads(path.read_text()) if path.exists() else None
