#!/bin/bash
#SBATCH --job-name=envfam-smoke
#SBATCH --partition=gpu_large
#SBATCH --qos=gpu_large
#SBATCH --gres=gpu:4g.96gb:1
#SBATCH --cpus-per-gpu=24
#SBATCH --mem-per-gpu=96G
#SBATCH --time=04:00:00
#SBATCH --output=envfam-smoke-%j.out
# The smoke test (PLAN.md section 9): the whole pipeline, scaled down (EF_SCALE=smoke: 100-step trainings,
# 2-episode rollouts, check task F only), on the slice the pilot will use. About 2 hours on gpu_large (the
# #SBATCH lines), longer on gpu_medium. Submit with slurm/submit.sh:
#   bash slurm/submit.sh smoke [large|medium]
# 1. the preflight (slurm/check.sh)
# 2. base/F trained alone, killed after its first resume checkpoint and resumed (solo training speed)
# 3. the worker runs the rest of the smoke plan: every kind of item, as many trainings at once as the pilot
#    runs on this slice (2 on large, 1 on medium)
# 4. the report, with measured speeds and the projected pilot time: $EF_STORE/smoke_report/summary.md
# Runs go to $EF_STORE/smoke/, deleted at the start of every smoke test.
set -uo pipefail
export EF_PROJECT_DIR="${EF_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
[ -f "$EF_PROJECT_DIR/slurm/env.sh" ] || { echo "submit from the repo root"; exit 2; }
export EF_SCALE=smoke
unset EF_RUNS_DIR   # always $EF_STORE/smoke (deleted below), whatever the submitting shell had
source "$EF_PROJECT_DIR/slurm/env.sh"
cd "$EF_PROJECT_DIR"
# The slice the job runs on (its partition) sets how many trainings run at once and how the CPUs are split
# (slurm/slices.sh). Values exported by the submitting shell win, for re-tuning.
EF_SLICE="${SLURM_JOB_PARTITION:-gpu_large}"; EF_SLICE="${EF_SLICE#gpu_}"
source "$EF_PROJECT_DIR/slurm/slices.sh" "$EF_SLICE" || exit 2
export EF_SLICE EF_GPU_SLOTS="${EF_GPU_SLOTS:-$SLICE_GPU_SLOTS}" EF_DATA_WORKERS="${EF_DATA_WORKERS:-$SLICE_DATA_WORKERS}" \
    EF_EVAL_WORKERS="${EF_EVAL_WORKERS:-$SLICE_EVAL_WORKERS}"
SPLIT="slice $EF_SLICE: $EF_GPU_SLOTS GPU slot(s), $EF_DATA_WORKERS data workers per training, $EF_EVAL_WORKERS simulators, $EF_CPUS CPUs"
echo "=== $(date)  smoke job ${SLURM_JOB_ID:-none} on $(hostname)  runs $EF_RUNS_DIR"
echo "    $SPLIT"
bash slurm/check.sh || exit 1

case "$EF_RUNS_DIR" in */smoke) rm -rf "$EF_RUNS_DIR" ;; *) echo "refusing to delete $EF_RUNS_DIR"; exit 2 ;; esac
mkdir -p "$EF_RUNS_DIR/_logs"

# 2. Kill and resume (a training of its own process group, so its DataLoader workers die with it).
LOG="$EF_RUNS_DIR/_logs/train_base~F.log"
echo "=== $(date)  base/F alone: train, kill after the first checkpoint, resume"
setsid "$MAIN_PY" -m envfam.train_run --run base/F >> "$LOG" 2>&1 &
PID=$!
for _ in $(seq 1 360); do
    [ -f "$EF_RUNS_DIR/base/F/resume.pt" ] && break
    kill -0 "$PID" 2>/dev/null || break
    sleep 5
done
if [ ! -f "$EF_RUNS_DIR/base/F/resume.pt" ]; then
    echo "SMOKE FAILED: base/F wrote no resume checkpoint (log: $LOG)"; tail -30 "$LOG"; exit 1
fi
kill -9 -- -"$PID"; wait "$PID" 2>/dev/null
echo "killed base/F at its checkpoint; resuming"
"$MAIN_PY" -m envfam.train_run --run base/F >> "$LOG" 2>&1 || { echo "SMOKE FAILED: resume (log: $LOG)"; tail -30 "$LOG"; exit 1; }
grep -q "resuming at step" "$LOG" || { echo "SMOKE FAILED: base/F did not resume from its checkpoint"; exit 1; }
echo "kill and resume ok"

# 3. Everything else, as the pilot runs it.
echo "=== $(date)  the smoke plan"
"$MAIN_PY" -m envfam.worker
STATUS=$?

# 4. Report with timings and the projected pilot time.
"$MAIN_PY" -m envfam.report --out "$EF_STORE/smoke_report" || { echo "SMOKE FAILED: the report"; exit 1; }
echo "=== $(date)  smoke test $([ "$STATUS" = 0 ] && echo passed || echo FAILED): $EF_STORE/smoke_report/summary.md"
exit "$STATUS"
