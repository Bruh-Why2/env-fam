#!/bin/bash
# LIBERO rollouts of one run's weights: a policy server on the GPU plus parallel simulator processes.
# Run by envfam/worker.py inside the pilot job (or by hand inside any allocation with a GPU):
#   bash slurm/eval.sh <run|base> <weights: final|step_000500|base> <tasks e.g. F,G> [videos=0]
# Results: $EF_RUNS_DIR/<run>/eval/<weights>/<task>.json; finished tasks are skipped on rerun.
# EF_EVAL_WORKERS sets the number of simulator processes (default: the job's CPUs minus 1).
set -euo pipefail
source "${EF_PROJECT_DIR:?export EF_PROJECT_DIR (slurm/env.sh does)}/slurm/env.sh"

RUN="$1"; WEIGHTS="$2"; TASKS="$3"; VIDEOS="${4:-0}"
OUT="$EF_RUNS_DIR/$RUN/eval/$WEIGHTS"
PORT=$("$MAIN_PY" -c "import socket; s = socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])")
WORKERS="${EF_EVAL_WORKERS:-$(( EF_CPUS > 2 ? EF_CPUS - 1 : 1 ))}"
# Mesa has one EGL device (0); with EF_RENDER=gpu, render on this job's GPU.
GPU_ID="${CUDA_VISIBLE_DEVICES:-}"; GPU_ID="${GPU_ID%%,*}"
if [ "$EF_RENDER" = gpu ] && [[ "$GPU_ID" =~ ^[0-9]+$ ]]; then RENDER_DEVICE="$GPU_ID"; else RENDER_DEVICE=0; fi
echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  run $RUN  weights $WEIGHTS  tasks $TASKS  port $PORT  workers $WORKERS  render $EF_RENDER:$RENDER_DEVICE"

"$MAIN_PY" -m envfam.eval.serve --run "$RUN" --weights "$WEIGHTS" --port "$PORT" &
SERVER=$!
CUDA_VISIBLE_DEVICES="" MUJOCO_EGL_DEVICE_ID="$RENDER_DEVICE" "$SIM_PY" "$EF_PROJECT_DIR/envfam/eval/libero_client.py" \
    --port "$PORT" --out "$OUT" --tasks "$TASKS" --workers "$WORKERS" --videos "$VIDEOS" &
CLIENT=$!

# Whichever exits first decides: the client finishing is success; the server dying is a failure (the
# client would otherwise wait for it forever).
set +e
wait -n "$SERVER" "$CLIENT"
STATUS=$?
if kill -0 "$CLIENT" 2>/dev/null; then
    echo "policy server exited first (status $STATUS); stopping the client" >&2
    pkill -P "$CLIENT"; kill "$CLIENT"; wait "$CLIENT"
    exit 1
fi
kill "$SERVER" 2>/dev/null; wait "$SERVER"
exit "$STATUS"
