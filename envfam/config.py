"""Paths, tasks and the frozen recipe of the pilot (PLAN.md).

Change a value here (and commit it), not on the command line, so every run of the pilot uses the same
recipe. Paths come from environment variables set by slurm/env.sh.

EF_SCALE=smoke shrinks every size (steps, frames, episodes, tasks) for the smoke test, which runs the
whole pipeline end to end in about two hours (slurm/smoke.sbatch). Anything else means the pilot.
"""

from dataclasses import dataclass
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
RUNS_DIR = Path(os.environ.get("EF_RUNS_DIR", PROJECT_DIR / "runs"))
DATA_DIR = Path(os.environ.get("EF_DATA_DIR", PROJECT_DIR / "data"))
GOAL_DATASET = DATA_DIR / "libero_goal_no_noops_1.0.0_lerobot"

BASE_MODEL = os.environ.get("EF_BASE_MODEL", "nvidia/GR00T-N1.6-3B")
EMBODIMENT = "libero_panda"
# Video decoder for the demos (AV1). "pyav" uses the FFmpeg bundled in the av wheel, so it works on any
# node (vla-unlearning's choice). Do not use GR00T's "opencv" reader: it returns BGR frames.
VIDEO_BACKEND = os.environ.get("EF_VIDEO_BACKEND", "pyav")
SCALE = os.environ.get("EF_SCALE", "pilot")

# --- Tasks (PLAN.md section 1) --------------------------------------------------------------------------
# Letters as in vla-unlearning (vlu/tasks.py), so results can be compared with its runs.
TASKS = {
    "A": "open_the_middle_drawer_of_the_cabinet",
    "B": "put_the_bowl_on_the_stove",
    "C": "put_the_wine_bottle_on_top_of_the_cabinet",
    "D": "open_the_top_drawer_and_put_the_bowl_inside",
    "E": "put_the_bowl_on_top_of_the_cabinet",
    "F": "put_the_wine_bottle_on_the_rack",
    "G": "turn_on_the_stove",
    "H": "push_the_plate_to_the_front_of_the_stove",
    "I": "put_the_cream_cheese_in_the_bowl",
    "J": "put_the_bowl_on_the_plate",
}
# Trained together into LIBERO-GR00T: every bowl-grasping task (B, D, E, J) and both drawer tasks (A, D),
# so no check task grasps an object or uses a motion that was trained.
FAMILIAR = ("A", "B", "D", "E", "J")
# Learned one at a time, from base and from LIBERO-GR00T.
PILOT_CHECK = ("C", "F", "G", "H", "I")
# The check tasks of the top-k check and its controls (least overlap with FAMILIAR).
PILOT_BUDGET_TASKS = ("F", "G", "I")
# The smoke test runs every kind of item once, on one check task.
CHECK, BUDGET_TASKS = (("F",), ("F",)) if SCALE == "smoke" else (PILOT_CHECK, PILOT_BUDGET_TASKS)
# The follow-ups (PLAN.md sections 10 to 13); without G, which every pilot run learned to 1.00.
PILOT_FOLLOWUP_TASKS = ("F", "I")
FOLLOWUP_TASKS = ("F",) if SCALE == "smoke" else PILOT_FOLLOWUP_TASKS


def instruction(letter: str) -> str:
    """The task's instruction, as in the dataset and LIBERO."""
    return TASKS[letter].replace("_", " ")


# --- Model layout -------------------------------------------------------------------------------------
# The ranked units: GR00T N1.6's 32 DiT blocks and the 4 LLM layers its default fine-tune trains. The code
# reads them from the model and stops if the real model has another layout (envfam/model.py).
DIT_BLOCKS = 32
VLM_LAYERS = 4
DIT_KIND = {0: "x-text", 1: "self", 2: "x-image", 3: "self"}  # block i is of kind DIT_KIND[i % 4]


@dataclass(frozen=True)
class Recipe:
    # --- Training (vla-unlearning's recipe: Liu et al. 2026's continual GR00T, NVIDIA's defaults) ---
    lr: float = 1e-4
    weight_decay: float = 1e-5
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    batch_size: int = 16
    seed: int = 0
    # --- Stage 1: LIBERO-GR00T ---
    libero_steps: int = 20_000
    libero_save_at: tuple = (10_000,)
    # Mean success on its own five tasks needed before anything starts from LIBERO-GR00T (PLAN.md section 2).
    gate: float = 0.8
    # --- Stages 2 and 3: learning one check task ---
    task_steps: int = 3_000
    speed_snapshots: tuple = (500, 1_000)  # rollouts here too: stage 2 on BUDGET_TASKS, and the follow-ups of PLAN.md 10, 13
    budgets: tuple = (2, 8)  # top-k units of the top-k check
    control_k: int = 2  # units of the swap and random controls
    random_draws: int = 3  # random units from base: how many draws per task (PLAN.md section 11)
    # --- Held-out demos and measurements ---
    held_out_demos: int = 5  # per check task, never trained on
    change_frames: int = 64  # held-out frames on which unit changes are measured
    change_batch: int = 16
    probe_frames: int = 32  # fixed batch of each task's held-out loss curve
    log_every: int = 50
    probe_every: int = 250
    # --- Rollouts (vla-unlearning's protocol) ---
    eval_episodes: int = 50  # one per fixed LIBERO initial state
    eval_max_steps: int = 300
    eval_wait_steps: int = 10
    n_action_steps: int = 8  # actions executed from each predicted 16-step chunk
    eval_seed: int = 0

    def save_every(self, steps: int) -> int:
        """Steps between resume checkpoints: 1000 for a 3k-step run, 2500 for LIBERO-GR00T."""
        return max(1, min(2_500, steps // 3))


SMOKE_RECIPE = Recipe(
    libero_steps=100, libero_save_at=(50,), gate=0.0, task_steps=100, speed_snapshots=(20, 40),
    change_frames=8, change_batch=4, probe_frames=4, log_every=10, probe_every=20, eval_episodes=2, random_draws=2,
)
RECIPE = SMOKE_RECIPE if SCALE == "smoke" else Recipe()


def data_workers() -> int:
    """DataLoader processes per training (set per GPU slice in slurm/slices.sh)."""
    return int(os.environ.get("EF_DATA_WORKERS", "4"))
