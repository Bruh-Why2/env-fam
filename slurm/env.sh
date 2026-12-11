# Paths and environment of every env-fam job. Source it; do not run it.
#   source slurm/env.sh
#
# env-fam has no setup of its own: it reuses what vla-unlearning's scripts/setup_cluster.sh installed under
# that project's store (VLU_STORE): the pinned Isaac-GR00T checkout with its two Python environments, the
# GR00T-N1.6-3B checkpoint, LIBERO's config and the LIBERO-Goal dataset with its statistics.
# Per-user settings go in slurm/env.local.sh (git-ignored; copy slurm/env.local.sh.example):
#   export EF_VLU_STORE=/scratch/$USER/VLA        # vla-unlearning's VLU_STORE (required)
#   export EF_STORE=/scratch/$USER/env-fam        # where env-fam's runs go (default: $EF_VLU_STORE/env-fam)
#   export EF_HF_HOME=/path/to/hf_home            # if vla-unlearning used VLU_HF_HOME

EF_PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export EF_PROJECT_DIR
[ -f "$EF_PROJECT_DIR/slurm/env.local.sh" ] && source "$EF_PROJECT_DIR/slurm/env.local.sh"

export EF_VLU_STORE="${EF_VLU_STORE:?set EF_VLU_STORE (the VLU_STORE of vla-unlearning) in slurm/env.local.sh}"
export EF_STORE="${EF_STORE:-$EF_VLU_STORE/env-fam}"
export EF_DATA_DIR="$EF_VLU_STORE/data"
# An EF_RUNS_DIR already exported wins: slurm/eval.sh sources this file again inside the worker, and must
# write where the worker looks. The sbatch scripts unset it first, so a submitting shell's value is ignored.
if [ -n "${EF_RUNS_DIR:-}" ]; then
    export EF_RUNS_DIR
elif [ "${EF_SCALE:-pilot}" = smoke ]; then
    export EF_RUNS_DIR="$EF_STORE/smoke"       # the smoke test's throw-away runs
else
    export EF_RUNS_DIR="$EF_STORE/runs"
fi
export HF_HOME="${EF_HF_HOME:-$EF_VLU_STORE/hf_cache}"
export LIBERO_CONFIG_PATH="$EF_VLU_STORE/libero_config"

# Isaac-GR00T, pinned to the commit vla-unlearning uses; envfam/model.py mirrors its fine-tune code.
export GR00T_DIR="$EF_VLU_STORE/external/Isaac-GR00T"
export GR00T_COMMIT="ead52833afbbf4243f8cd5e7664f48a94de03b19"   # n1.6-release, 2026-04-14
MAIN_PY="$GR00T_DIR/.venv/bin/python"                                  # GR00T, torch, GPU
SIM_PY="$GR00T_DIR/gr00t/eval/sim/LIBERO/libero_uv/.venv/bin/python"   # LIBERO simulator, CPU
export MAIN_PY SIM_PY
export PYTHONPATH="$EF_PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # jobs never download
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# MuJoCo rendering: Mesa's software EGL (EF_RENDER=mesa, default), needed on MIG slices, which have no
# graphics API; EF_RENDER=gpu uses the NVIDIA EGL driver of a full GPU.
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export EF_RENDER="${EF_RENDER:-mesa}"
MESA_EGL=/usr/share/glvnd/egl_vendor.d/50_mesa.json
if [ "$EF_RENDER" = mesa ] && [ -f "$MESA_EGL" ]; then
    export __EGL_VENDOR_LIBRARY_FILENAMES="$MESA_EGL"
else
    [ "$EF_RENDER" = mesa ] && echo "warning: no $MESA_EGL on $(hostname): rendering falls back to the GPU driver" >&2
    unset __EGL_VENDOR_LIBRARY_FILENAMES
fi
# render_device prints the EGL device the simulators render on (robosuite reads MUJOCO_EGL_DEVICE_ID). With
# EF_RENDER=gpu: this job's GPU. With Mesa: its software device, looked up, since its number depends on the node:
# Mesa lists the node's GPUs first (gpu01: devices 0-7, "Permission denied") and itself after them (8).
render_device() {
    local gpu="${CUDA_VISIBLE_DEVICES:-}"; gpu="${gpu%%,*}"
    if [ "$EF_RENDER" = gpu ] && [[ "$gpu" =~ ^[0-9]+$ ]]; then echo "$gpu"; return; fi
    local found
    found=$(CUDA_VISIBLE_DEVICES="" "$SIM_PY" "$EF_PROJECT_DIR/envfam/eval/render_check.py" --find 2>/dev/null | tail -n 1)
    [[ "$found" =~ ^[0-9]+$ ]] && echo "$found"
}

# Slurm copies the submitting shell's soft limits into the job, and the login node allows only 200 processes per
# user ("ulimit -u"). That limit counts every thread of the user on the node, and a job here runs hundreds:
# trainings with their DataLoader workers, the policy server, and simulators whose software renderer starts a
# thread per CPU. Past it no thread starts: "Cannot allocate memory: avcodec_open2(libdav1d)" in job 22472.
# Raise it to the node's hard limit; slurm/check.sh fails if that is still too low.
ulimit -S -u "$(ulimit -H -u)" 2>/dev/null || true

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"   # simulator workers: one thread each
export TOKENIZERS_PARALLELISM=false              # the tokenizer runs in DataLoader workers
# CPUs of this job (not plain nproc: GNU nproc honours OMP_NUM_THREADS, set to 1 above).
EF_CPUS=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
export EF_CPUS
