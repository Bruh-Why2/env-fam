#!/bin/bash
# Preflight inside a GPU job: is everything env-fam reuses from vla-unlearning in place, and does it run on
# this GPU? Fails fast (minutes) instead of hours into the pilot.
#   bash slurm/check.sh
set -euo pipefail
source "${EF_PROJECT_DIR:?export EF_PROJECT_DIR}/slurm/env.sh"
fail() { echo "CHECK FAILED: $1" >&2; exit 1; }
MIN_THREADS=2000   # a large-slice job peaks at several hundred; the usage log's "threads" shows the real count

echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  cpus $EF_CPUS  runs $EF_RUNS_DIR  scale ${EF_SCALE:-pilot}"
nvidia-smi -L || true
free -g | head -2
df -h "$EF_STORE" 2>/dev/null || df -h "$(dirname "$EF_STORE")"
# The job's limits: a failure to allocate memory or start a thread can come from any of these.
cgroup_limit() {  # the nearest limit in cgroup (v2) file $1, from this shell's cgroup up: Slurm sets it on the job's
    local dir v
    dir="/sys/fs/cgroup$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup)"; dir="${dir%/}"
    while :; do
        v=$(cat "$dir/$1" 2>/dev/null) && [ -n "$v" ] && [ "$v" != max ] && { echo "$v"; return; }
        [ "$dir" = /sys/fs/cgroup ] || [ "$dir" = / ] && { echo -; return; }
        dir=$(dirname "$dir")
    done
}
MEM_MAX=$(cgroup_limit memory.max); [[ "$MEM_MAX" =~ ^[0-9]+$ ]] && MEM_MAX="$(( MEM_MAX / 2**30 )) GB"
echo "limits: virtual memory $(ulimit -v), data $(ulimit -d), processes+threads $(ulimit -u) (hard $(ulimit -H -u)), open files $(ulimit -n);" \
     "overcommit mode $(cat /proc/sys/vm/overcommit_memory 2>/dev/null || echo -);" \
     "cgroup memory.max $MEM_MAX, pids.max $(cgroup_limit pids.max)"
# Every thread of this user on the node counts against "ulimit -u" (slurm/env.sh raises it as far as it goes).
NPROC=$(ulimit -u)
[ "$NPROC" = unlimited ] || [ "$NPROC" -ge "$MIN_THREADS" ] || fail "the job may run only $NPROC processes+threads per \
user (ulimit -u; hard limit $(ulimit -H -u)); it needs over $MIN_THREADS. Ask the admins to raise it for jobs"
echo "env-fam commit $(git -C "$EF_PROJECT_DIR" rev-parse --short HEAD 2>/dev/null)$(git -C "$EF_PROJECT_DIR" diff --quiet 2>/dev/null || echo -dirty)"

[ -x "$MAIN_PY" ] || fail "no GR00T environment at $MAIN_PY (run vla-unlearning's scripts/setup_cluster.sh)"
[ -x "$SIM_PY" ] || fail "no simulator environment at $SIM_PY"
HEAD=$(git -C "$GR00T_DIR" rev-parse HEAD)
[ "$HEAD" = "$GR00T_COMMIT" ] || fail "Isaac-GR00T is at $HEAD, not the pinned $GR00T_COMMIT"
DATASET="$EF_DATA_DIR/libero_goal_no_noops_1.0.0_lerobot"
[ -f "$DATASET/meta/stats.json" ] || fail "LIBERO-Goal or its statistics missing at $DATASET"
[ -f "$DATASET/meta/modality.json" ] || fail "modality.json missing in $DATASET/meta"

# flash-attn on this GPU (Blackwell): a missing kernel image fails here, not hours later.
"$MAIN_PY" - <<'PY' || fail "the GPU check failed"
import torch, flash_attn, transformers
from flash_attn import flash_attn_func
print("torch", torch.__version__, "cuda", torch.version.cuda, "flash_attn", flash_attn.__version__,
      "transformers", transformers.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0),
      f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB")
q, k, v = (torch.randn(2, 64, 8, 64, device="cuda", dtype=torch.bfloat16) for _ in range(3))
out = flash_attn_func(q, k, v)
ref = torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
err = float((out.float() - ref.float()).abs().max())
assert err < 2e-2, f"flash-attn differs from PyTorch's attention by {err}"
print(f"flash-attn ok (max difference to PyTorch {err:.1e})")
PY
"$MAIN_PY" -c "import envfam.change, envfam.train_run, envfam.eval.serve, envfam.report; print('envfam imports ok')" ||
    fail "envfam does not import in the GR00T environment"
# GR00T's processor (tokenizer, image transforms, pinned statistics): what every training, change measurement
# and policy server builds first. Seconds, no model weights.
"$MAIN_PY" -c "from envfam.model import build_processor, gr00t_config; build_processor(gr00t_config()); print('GR00T processor ok')" ||
    fail "GR00T's processor cannot be built"
"$SIM_PY" -c "import mujoco, robosuite, libero.libero; print('sim env ok: mujoco', mujoco.__version__)" ||
    fail "the simulator environment does not import"
# What envfam/eval/libero_client.py imports there, from where slurm/eval.sh starts it (this folder): envfam,
# GR00T's LIBERO env and its policy client.
"$SIM_PY" -c "import envfam.config, gr00t.eval.sim.LIBERO.libero_env, gr00t.policy.server_client; print('sim env imports envfam and the GR00T client ok')" ||
    fail "the simulator environment cannot import envfam or GR00T's LIBERO client"
# Rendering, as slurm/eval.sh starts the simulators: a LIBERO env opens an offscreen OpenGL context on reset.
# (Mesa's "libEGL warning" lines are its attempts on the node's GPUs, which it may not open.)
RENDER_DEVICE=$(render_device) || RENDER_DEVICE=none
CUDA_VISIBLE_DEVICES="" MUJOCO_EGL_DEVICE_ID="$RENDER_DEVICE" "$SIM_PY" "$EF_PROJECT_DIR/envfam/eval/render_check.py" ||
    fail "the simulators cannot render (EF_RENDER=$EF_RENDER, EGL device $RENDER_DEVICE): see the device list above"
echo "checks passed"
