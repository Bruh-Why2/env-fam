#!/bin/bash
#SBATCH --job-name=envfam-pilot
#SBATCH --partition=gpu_large
#SBATCH --qos=gpu_large
#SBATCH --gres=gpu:4g.96gb:1
#SBATCH --cpus-per-gpu=24
#SBATCH --mem-per-gpu=96G
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --output=envfam-pilot-%j.out
# The whole pilot in one job at a time, on a gpu_large slice (the whole card; the #SBATCH lines) or a
# gpu_medium one (half the card, about twice as long). Submit with slurm/submit.sh:
#   bash slurm/submit.sh pilot [large|medium]
# 1. first launch: the preflight (slurm/check.sh)
# 2. the worker runs the plan (envfam/worker.py): two GPU items and one rollout at a time
# 3. when everything is done: the report, in $EF_STORE/report/
# 15 minutes before the time limit (Slurm's USR1) the job queues its own successor, which carries on: the
# worker starts no new items, a training cut off resumes from its checkpoint, finished items are skipped.
# Do not submit a second pilot job while one runs (one card's worth is the cluster cap; the worker refuses).
set -uo pipefail
export EF_PROJECT_DIR="${EF_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
[ -f "$EF_PROJECT_DIR/slurm/env.sh" ] || { echo "submit from the repo root"; exit 2; }
unset EF_SCALE EF_RUNS_DIR   # the pilot and its runs folder, whatever the submitting shell had
source "$EF_PROJECT_DIR/slurm/env.sh"
cd "$EF_PROJECT_DIR"
# The slice the job runs on (its partition) sets how many trainings run at once and how the CPUs are split
# (slurm/slices.sh). Values exported by the submitting shell win, for re-tuning.
EF_SLICE="${SLURM_JOB_PARTITION:-gpu_large}"; EF_SLICE="${EF_SLICE#gpu_}"
source "$EF_PROJECT_DIR/slurm/slices.sh" "$EF_SLICE" || exit 2
export EF_SLICE EF_GPU_SLOTS="${EF_GPU_SLOTS:-$SLICE_GPU_SLOTS}" EF_DATA_WORKERS="${EF_DATA_WORKERS:-$SLICE_DATA_WORKERS}" \
    EF_EVAL_WORKERS="${EF_EVAL_WORKERS:-$SLICE_EVAL_WORKERS}"
SPLIT="slice $EF_SLICE: $EF_GPU_SLOTS GPU slot(s), $EF_DATA_WORKERS data workers per training, $EF_EVAL_WORKERS simulators, $EF_CPUS CPUs"
echo "=== $(date)  pilot job ${SLURM_JOB_ID:-none} on $(hostname)$([ -n "${EF_SUCCESSOR:-}" ] && echo ", successor")  runs $EF_RUNS_DIR"
echo "    $SPLIT"

if [ -z "${EF_SUCCESSOR:-}" ]; then
    bash slurm/check.sh || exit 1
fi

SUCCESSOR=
WORKER=
queue_successor() {
    echo "=== $(date)  time limit near: queueing a successor; the worker starts no new items"
    [ -n "$WORKER" ] && kill -USR1 "$WORKER" 2>/dev/null
    local queued
    if queued=$(bash "$EF_PROJECT_DIR/slurm/submit.sh" pilot "$EF_SLICE" --after "$SLURM_JOB_ID"); then
        SUCCESSOR=${queued%%;*}
        echo "successor: job $SUCCESSOR"
    else
        echo "could not queue a successor: submit again with  bash slurm/submit.sh pilot $EF_SLICE"
    fi
}
trap queue_successor USR1

RETRY=$([ -z "${EF_SUCCESSOR:-}" ] && echo --retry-failed)  # a successor does not retry: a failure would repeat
"$MAIN_PY" -m envfam.worker $RETRY &
WORKER=$!
# Wait through the trap: a trapped signal interrupts `wait`, so wait again while the worker lives.
while true; do
    wait "$WORKER"; STATUS=$?
    kill -0 "$WORKER" 2>/dev/null || break
done
trap '' USR1
# If the last wait was cut short by the signal, the worker's own status is still to collect; if not, the
# worker is already reaped and this wait says 127.
wait "$WORKER"; LAST=$?
[ "$LAST" != 127 ] && STATUS=$LAST

# Worker status: 0 = every item done, 1 = blocked (a failed item, or the gate), 2 = stopped with items left.
"$MAIN_PY" -m envfam.worker --status | tail -1
case "$STATUS" in
    0) [ -z "$SUCCESSOR" ] && { "$MAIN_PY" -m envfam.report --out "$EF_STORE/report" || echo "WARNING: the report failed"; } ;;
    1) echo "=== blocked: see the FAILED lines above, or the gate (README: if the gate fails)" ;;
    2) if [ -n "$SUCCESSOR" ]; then echo "=== stopped for the time limit; job $SUCCESSOR carries on"; STATUS=0
       else echo "=== stopped with items left and no successor queued: submit again with  bash slurm/submit.sh pilot $EF_SLICE"; fi ;;
esac
exit "$STATUS"
