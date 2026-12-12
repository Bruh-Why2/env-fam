# The GPU slices env-fam runs on, and how a job on each splits its work. Source it with the slice's name:
#   source slurm/slices.sh medium     # sets SLICE_SBATCH, SLICE_GPU_SLOTS, ...; fails for an unknown slice
# Used by slurm/submit.sh (the sbatch resources) and by the sbatch scripts (the split, from the partition the
# job runs on).
#
# Cluster: an RTX PRO 6000 card is 4 MIG units. gpu_large = 4g.96gb (the whole card), gpu_medium = 2g.48gb
# (half its compute, memory and CPUs); one running job per partition, 48 h at most. On medium everything
# runs about half as fast, so the pilot takes about twice as long. gpu_small (1g.24gb) is not offered: a
# training of all units needs about 33 GB (vla-unlearning, batch 16).
#
# The split of the job's CPUs: each training has 1 process + SLICE_DATA_WORKERS DataLoader processes; a
# rollout has a policy server + SLICE_EVAL_WORKERS simulator processes (software rendering, CPU-bound).
#   large:  2 trainings x (1 + 4) + 1 server + 12 simulators = 23 of 24 CPUs; 2 trainings ~ 66 GB of 96
#   medium: 1 training  x (1 + 4) + 1 server +  6 simulators = 12 of 12 CPUs; 1 training + server ~ 40 GB of 48
# Re-tune the workers from the smoke report's data-wait column and the GPU memory from its slice column.
# Job RAM measured in smoke job 22744 (medium; usage.jsonl, programs without file cache): LIBERO-GR00T's
# training (5 tasks' demos, 12.6 GB in its main process) with its 4 DataLoader processes ~20 GB; a rollout
# (server + 6 simulators) ~7 GB, more while its server loads the model; a one-task training ~11 GB. The
# weights saves no longer copy all trainable weights to RAM (envfam/model.py save_weights): that copy, at the
# end of LIBERO-GR00T's training beside a rollout, hit the 48 GB limit.

case "${1:-}" in
    large)
        SLICE_SBATCH=(--partition=gpu_large --qos=gpu_large --gres=gpu:4g.96gb:1 --cpus-per-gpu=24 --mem-per-gpu=96G)
        SLICE_GPU_SLOTS=2 SLICE_DATA_WORKERS=4 SLICE_EVAL_WORKERS=12 SLICE_SMOKE_TIME=04:00:00 ;;
    medium)
        SLICE_SBATCH=(--partition=gpu_medium --qos=gpu_medium --gres=gpu:2g.48gb:1 --cpus-per-gpu=12 --mem-per-gpu=48G)
        SLICE_GPU_SLOTS=1 SLICE_DATA_WORKERS=4 SLICE_EVAL_WORKERS=6 SLICE_SMOKE_TIME=06:00:00 ;;
    *)
        echo "unknown GPU slice '${1:-}': env-fam runs on large (gpu_large) or medium (gpu_medium)" >&2
        false ;;
esac
