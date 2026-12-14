# env-fam

Does environment familiarisation make task learning local in GR00T N1.6? A pilot of a few days on one
RTX PRO 6000 (cluster `gpu_large`, or `gpu_medium` at about twice the time). The research plan, the run list and the decision rule are in
[PLAN.md](PLAN.md); this file explains how to run it.

## Layout

```
envfam/
  config.py      paths, tasks (A-J, familiar A B D E J, check C F G H I), the frozen recipe, smoke sizes
  units.py       the 36 units, scopes (which units train), unit choice of the few-unit runs (top / swap / rand / interface), with or without the interface
  model.py       GR00T as NVIDIA's LIBERO fine-tune builds it; weight files
  data.py        demos per task, the held-out split, deterministic batches
  runs.py        run names (libero, base/F, libero/F/top2, ...) and where their files and results are
  train.py       the training loop (AdamW + cosine, bf16, resumable)
  train_run.py   CLI: train one run
  change.py      CLI: per-unit change of a stage-2 run (PLAN.md section 4)
  plan.py        the pilot's items, when each can run, and each one's state
  worker.py      CLI: runs the items inside one job (2 GPU items + 1 rollout at once)
  report.py      CLI: summary.md, CSVs, figures, the section-7 decision
  timing.py      the report's speed and memory section, and the smoke test's projected pilot time
  eval/          serve.py (policy server, GPU) + libero_client.py (simulator, CPU); render_check.py (preflight)
slurm/           submit.sh (submit a job on a slice), slices.sh (large / medium: resources and work split),
                 env.sh, check.sh (preflight), eval.sh (one rollout item), smoke.sbatch, pilot.sbatch
tests/           CPU checks with a fake GR00T-shaped model (no GR00T, data or GPU needed)
```

Code copied from vla-unlearning (model building, data, training loop, rollouts) is marked as such in each
module's docstring.

## Setup (once)

env-fam installs nothing: it reuses vla-unlearning's cluster setup (the pinned Isaac-GR00T checkout and
its two Python environments, the GR00T-N1.6-3B checkpoint, LIBERO's config, the LIBERO-Goal dataset with
its statistics). If vla-unlearning's `scripts/setup_cluster.sh` has not run on the cluster, run it first.

```bash
git clone <this repo> && cd env-fam
cp slurm/env.local.sh.example slurm/env.local.sh   # then check the two paths in it
```

## GPU slices

Both jobs run on one GPU slice, chosen when submitting (`slurm/slices.sh`):

| slice | partition | GPU | CPUs, RAM | at once | pilot time |
|---|---|---|---|---|---|
| `large` (default) | `gpu_large` | 4g.96gb, the whole card | 24, 96 GB | 2 trainings + 1 rollout (12 simulators) | the projection |
| `medium` | `gpu_medium` | 2g.48gb, half the card | 12, 48 GB | 1 training + 1 rollout (6 simulators) | about twice large's |

The cluster runs one job per partition, so medium never gets more than half a card. Choose medium when
`gpu_large` is hard to get. `gpu_small` (24 GB) is too small for a training of all units (about 33 GB).
Run the smoke test on the slice the pilot will use: its numbers and projection are for that slice.

## 1. Smoke test (about 2 hours on large)

```bash
bash slurm/submit.sh smoke            # or: bash slurm/submit.sh smoke medium
```

The whole pipeline, scaled down (`EF_SCALE=smoke`: 100-step trainings, 2-episode rollouts, check task F
only), on the slice the pilot will use:

1. preflight: the reused environments and data exist, GR00T is at the pinned commit, flash-attn runs on
   the GPU, both environments import envfam;
2. base/F trained alone, killed at its first checkpoint, resumed;
3. every other kind of item once, through the worker, with as many trainings at once as the pilot runs;
4. `$EF_STORE/smoke_report/summary.md`: measured steps/s (alone and concurrent), GPU memory (each run's
   peak, and the most the slice held with everything on it), the job's peak RAM, data wait, seconds per
   rollout episode, and the **projected pilot time** on this slice.

Send back `envfam-smoke-<job>.out` and `$EF_STORE/smoke_report/`. The pilot's size (PLAN.md section 6)
is fixed from them before launch. Smoke runs go to `$EF_STORE/smoke/` and are deleted by the next smoke test.

## 2. The pilot

```bash
bash slurm/submit.sh pilot            # or: bash slurm/submit.sh pilot medium
```

One 48 h job at a time. 15 minutes before its time limit it queues its own successor on the same slice,
which carries on (trainings resume from their checkpoints; finished items are skipped). When everything is done, the report
is written to `$EF_STORE/report/`. Never run two pilot jobs at once (the worker refuses).

While it runs:

```bash
source slurm/env.sh
$MAIN_PY -m envfam.worker --status        # every item: done / running / ready / waiting (and why) / failed
tail -f $EF_RUNS_DIR/_logs/<item>.log     # one item's output
$MAIN_PY -m envfam.report --out /tmp/r    # the report so far
```

`$EF_RUNS_DIR/_logs/` also holds `schedule.jsonl` (when each item started and ended) and `usage.jsonl`
(every minute: the RAM the job's programs hold, the file cache, the job's limit, and how often the limit was
hit). Reaching the limit is also printed in the job's log as a `MEMORY:` line. sacct's MaxRSS is no guide
here: on this cluster it includes the file cache, so it sits at the job's limit once a few weight files
have been written. The job's log ends with what the worker's exit means: done (the report follows), blocked
(a failed item or the gate), or stopped for the time limit (the successor carries on).

**The follow-ups** (PLAN.md sections 10 to 13: only the interface, base with random pairs, what a new task costs the old
ones, and pairs with the interface frozen) are part of the same plan: submitting the pilot again after it has finished
runs only the items that are new, then rewrites the report.

A failed item is recorded in `$EF_RUNS_DIR/_failed/` and skipped (with everything that needs it). Items
cut off by the end of a job are not failures: the next job resumes them. The next fresh
`bash slurm/submit.sh pilot [medium]` retries failures; a successor does not. Moving between slices midway
is fine: `scancel` the job (and its queued successor), wait until it has ended, and submit on the other
slice. The new job carries on; a training that was cut off resumes from its last checkpoint.

**If LIBERO-GR00T fails its gate** (mean success on A B D E J below 0.8; `--status` says so), the runs
that start from it wait. Decide whether to train it longer: raise `libero_steps` in `envfam/config.py`,
move `$EF_RUNS_DIR/libero/weights.safetensors` aside (its eval results too), and resubmit. Training
restarts from the base model (the schedule depends on the step count).

## Outputs

`$EF_RUNS_DIR/<run>/` per run (see `envfam/runs.py`): weights (only what the run trained, fp32), snapshots,
`run.json` (units, parameter counts, commit, job), `train_log.jsonl`, `change.json` (stage 2),
`eval/<weights>/<task>.json` (rollouts). About 270 GB in total. A file with every trained parameter is 6.5 GB
(1.62 billion parameters in fp32, as counted in vla-unlearning's runs); the pilot keeps 24 of them
(LIBERO-GR00T and its 10k snapshot, the 10 stage-2 runs, their 12 snapshots at 500 and 1000 steps: ~155 GB),
21 stage-3 files of 1.7-2.7 GB (~40 GB), 12 interface-only
files of 1.3 GB (~16 GB), 6 random-pair files (~10 GB), and 36 frozen-interface files (~40 GB: 0.3-0.4 GB per
pair, 5 GB with every unit). A running training of all units adds its resume.pt (~19 GB)
until it finishes. If space runs short, the 12 stage-2 snapshots (~78 GB) can go once their rollouts are done.

Rollouts are reproducible: the policy server reseeds the sampling noise from each observation (and the
recipe's `eval_seed`), so the same observation gets the same noise however the parallel simulators'
requests interleave.

## Tests

```bash
cd tests
python test_model_train.py   # units, scopes, weight files, training changes only its scope, exact resume,
                             # the rollout noise seed
python test_change_data.py   # change measurement (zero / planted / input isolation), held-out split, batches
python test_plan_worker.py   # run names, unit choice, plan counts, readiness, worker order/slots/failures,
                             # stop signal, --status, report
```

They need torch, safetensors and numpy (CPU is enough) and take a few minutes. What they cannot check:
anything needing real GR00T weights, the dataset or the simulator; that is the smoke test's job.
