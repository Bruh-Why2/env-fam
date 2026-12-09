#!/bin/bash
# Submit the smoke test or the pilot on a GPU slice (slurm/slices.sh: large = gpu_large, the default, or
# medium = gpu_medium):
#   bash slurm/submit.sh smoke [large|medium]
#   bash slurm/submit.sh pilot [large|medium]
# Run it from anywhere; the job's log (envfam-<smoke|pilot>-<job>.out) goes to the repo root. Run the smoke
# test on the slice the pilot will use: its projected pilot time is for that slice.
# slurm/pilot.sbatch also queues its successor with it: ... pilot <slice> --after <job> (starts when that job
# ends, carries on its work, and prints only the new job's id).
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
USAGE="usage: bash slurm/submit.sh smoke|pilot [large|medium]"

WHAT="${1:-}"
case "$WHAT" in smoke|pilot) shift ;; *) echo "$USAGE" >&2; exit 2 ;; esac
SLICE=large
if [ $# -gt 0 ] && [[ "$1" != --* ]]; then SLICE="$1"; shift; fi
source "$DIR/slurm/slices.sh" "$SLICE" || exit 2

EXTRA=()
if [ $# -gt 0 ]; then
    { [ "$WHAT" = pilot ] && [ "$1" = --after ] && [ $# -eq 2 ]; } || { echo "$USAGE" >&2; exit 2; }
    EXTRA=(--parsable --dependency="afterany:$2")
    export EF_SUCCESSOR=1
else
    unset EF_SUCCESSOR   # a fresh submission: the preflight runs and failed items are retried
fi
TIME=$([ "$WHAT" = smoke ] && echo "$SLICE_SMOKE_TIME" || echo 2-00:00:00)

cd "$DIR"
# Command-line options override the script's #SBATCH lines (which are the large slice's).
exec sbatch "${SLICE_SBATCH[@]}" --time="$TIME" --export=ALL ${EXTRA[@]+"${EXTRA[@]}"} "slurm/$WHAT.sbatch"
