# env-fam: how much of learning a task is learning the environment?

A pilot of a few days on one RTX PRO 6000 (cluster `gpu_large`, 4g.96gb = the whole card; or `gpu_medium`,
half the card, at about twice the time). It checks
whether the idea behind the larger environment-familiarisation plan makes sense before anything is built
on it.

**Claim to test.** When GR00T N1.6 learns a LIBERO task from its base weights, much of what changes is
learning the environment, not the task. So a GR00T that already knows the environment ("LIBERO-GR00T")
learns a new task by changing far fewer layers, and those layers hold the task-specific part.

**Approach.** Make an approximate LIBERO-GR00T by training five LIBERO-Goal tasks together. Then learn
five other tasks one at a time, both from base GR00T and from LIBERO-GR00T. Compare which layers change,
and check by retraining with only a few layers whether those layers are enough.

---

## 1. Setting

**Model.** `nvidia/GR00T-N1.6-3B`, Isaac-GR00T pinned to the commit vla-unlearning uses (`slurm/env.sh`).
Its trainable parts in NVIDIA's default fine-tune (names as in vla-unlearning's drift output):

| Part | Contents | Role here |
|---|---|---|
| projectors | state encoder, action encoder, action decoder, position embedding, VL layer norm | interface: always trainable |
| DiT input/output | `timestep_encoder`, `proj_out_1`, `proj_out_2` | interface: always trainable |
| DiT blocks | 32 blocks: odd = self-attention; even = cross-attention, alternating text (0, 4, 8, ...) and image (2, 6, 10, ...) | **ranked units** 1-32 |
| VLM layers | top 4 LLM layers (12-15) | **ranked units** 33-36 |

The 36 ranked units are what the pilot measures and budgets. The code counts the blocks at load time and
stops if the layout differs.

**Data.** LIBERO-Goal (`libero_goal_no_noops_1.0.0_lerobot`, the copy vla-unlearning set up on
`/scratch`): one scene, ten tasks, about 36-48 demos each. Task letters as in vla-unlearning.

| Set | Tasks |
|---|---|
| **Familiarisation** (trained together) | A open the middle drawer · B bowl → stove · D open the top drawer, bowl inside · E bowl → top of cabinet · J bowl → plate |
| **Check** (learned one at a time) | C wine bottle → top of cabinet · F wine bottle → rack · G turn on the stove · H push the plate to the front of the stove · I cream cheese → bowl |

The split keeps task-level transfer low. All bowl-grasping tasks (B, D, E, J) and both drawer tasks
(A, D) are on the familiarisation side, so the check tasks never grasp an object or use a motion
(drawer, knob, push) that was trained. What each check task still shares with the familiarisation set:

| Check task | Overlap | Strength |
|---|---|---|
| F wine → rack | none (wine bottle and rack never appear) | lowest |
| G turn on stove | B puts the bowl on the stove: same place, different motion | weak |
| H push plate | J puts the bowl on the plate, B uses the stove; nothing is pushed | weak |
| I cream cheese → bowl | the bowl appears, here as a container; cream cheese never appears | weak |
| C wine → top of cabinet | E puts the bowl in the same place | medium |

Pick-and-place in general (C, F, I) and the scene itself are shared. The scene is the familiarity we want
to measure. Results are reported per check task, so an effect that follows overlap (C largest, F smallest)
can be told apart from one that does not.

**Held-out demos.** 5 demos of each check task are held out from training. They give the held-out loss
curves and the frames on which layer changes are measured (section 4).

**Recipe** (vla-unlearning's). AdamW, lr 1e-4, wd 1e-5, cosine decay, 5% warmup, grad clip 1, batch 16,
NVIDIA's colour jitter, state dropout 0, relative actions, 16-step action chunks of which 8 are executed,
real task instructions throughout. The optimizer and schedule restart in every run. Action normalisation
statistics are pinned to all ten tasks for every run, so they are identical everywhere.

**Rollouts.** 50 episodes per task, one per fixed LIBERO initial state, 300-step limit, 10 settling
steps. The policy's sampling noise is seeded from each observation plus eval seed 0, so a rollout is
reproducible however the parallel simulators interleave. Success rate with a 95% Wilson interval (about ±0.1 at
50 episodes). Rendering is Mesa software EGL (MIG slices have no graphics API).

## 2. Stage 1: LIBERO-GR00T

Train base GR00T on A, B, D, E, J together, with the default trainable scope (projectors, DiT, top-4 VLM
layers) and their real instructions. Each batch draws equally from the five tasks. 20k steps (a single
task reached 0.98 at 10k steps in vla-unlearning; five tasks share the steps here), saved at 10k and 20k.

Rollouts at 20k on A, B, D, E, J: LIBERO-GR00T should do these tasks well (average success about 0.8 or
more). If it does not, training continues from 20k before stage 2 starts. This model does know its five
tasks; that is accepted for the pilot.

## 3. Stage 2: learning each check task from both starts

Learn each check task (C, F, G, H, I) separately, from **base** and from **LIBERO-GR00T**: 10 runs.
Same trainable scope as stage 1 (all interface parts and all 36 units), 3k steps, the task's training
demos only. Held-out loss is logged every 250 steps.

Rollouts: every run's final weights on its task. For F, G and I also at steps 500 and 1000, to compare
how fast each start learns. Floors: base and LIBERO-GR00T on C, F, G, H, I before any learning
(LIBERO-GR00T should be near 0; if it is not, a task leaked).

## 4. Measuring how much each layer changed

Raw weight changes are a poor measure here: AdamW moves every trainable weight at a similar rate whether
it is needed or not. So each unit's change is measured by its effect, on the held-out frames of the task
(64 frames, fixed noise and diffusion timesteps):

    change(unit) = ||f_after(x) - f_before(x)|| / ||f_before(x)||

where f is the unit (a DiT block or VLM layer) with its weights before or after the fine-tune, and x is
the input that unit receives in the model before the fine-tune. Feeding both versions the same x
isolates the unit's own change from the changes of the layers below it.

**Readouts** for each (start, task):

1. **Profile:** the change of each of the 36 units, base and LIBERO-GR00T side by side.
2. **Concentration:** how many units hold 80% of the summed change. The claim predicts fewer from
   LIBERO-GR00T.
3. **Environment layers:** units in base's top list but not LIBERO-GR00T's. Base had to change them;
   LIBERO-GR00T had already learned them in stage 1.
4. **Task layers:** units in the top list from both starts, and how consistent LIBERO-GR00T's top units
   are across C, F, G, H, I. A common set across tasks is what continual learning would be built on.

## 5. Stage 3: are the top layers enough?

A unit can change a lot without being needed, so the ranking is checked by retraining.

**Top-k check.** For F, G and I (the least overlap), and from each start: rank the 36 units by that start's
own stage-2 change on that task. Then retrain the task from the same start with only the top **2** or top
**8** units trainable, plus the interface parts; the other units are frozen. Everything else as in stage 2.
The stage-2 run is the all-36 point. 3 tasks × 2 starts × 2 budgets = **12 runs**.

The two starts usually get different top units. That is intended: the check compares how many units each
start needs, each with its own best units.

**Controls** (all at top 2):

| Control | Runs | What it separates |
|---|---|---|
| **Swap**: LIBERO-GR00T trained with base's top 2; base trained with LIBERO-GR00T's top 2 | 6 | if LIBERO-GR00T also learns with base's units and base fails with LIBERO-GR00T's, the start makes the difference, not the particular units |
| **Random**: LIBERO-GR00T trained with 2 random units (drawn once per task, fixed seed, recorded) | 3 | if random units work as well as the top 2, the task does not sit in specific layers (familiarisation just makes the task easy); if clearly worse, it does |

Every stage-3 run is rolled out (50 episodes) at its final weights.

**Expected reading** (made-up numbers, for one task):

| Start | all 36 | top 8 | top 2 |
|---|---|---|---|
| LIBERO-GR00T | 0.96 | 0.94 | 0.92 |
| base | 0.96 | 0.70 | 0.30 |

## 6. Runs and cost

| Stage | Training runs | Steps each | Rollout evaluations |
|---|---|---|---|
| 1 LIBERO-GR00T | 1 | 20k | 5 |
| floors (no training) | – | – | 10 |
| 2 check tasks × 2 starts | 10 | 3k | 10 final + 12 at 500/1000 steps |
| 3 top-k | 12 | 3k | 12 |
| 3 swap + random | 9 | 3k | 9 |
| **Total** | **32** | **113k** | **58** (2,900 episodes) |

vla-unlearning measured 1.45 steps/s at 33 GB peak for a default-scope run on an A6000. The PRO 6000 rate
and the rollout time under software rendering are measured by the smoke test (section 9), and this
table is re-sized from those numbers before launch. If it must shrink, cut in this order: the 500/1000-step
rollouts (the held-out loss curves remain), stage 2 for C and H, the top-8 budget.

## 7. Decision

| Outcome | Reading | Next |
|---|---|---|
| On at least 2 of F, G, I: LIBERO-GR00T at top 2 within 0.1 of its all-36 success, base at top 2 clearly below its own; random clearly below top 2; stage-2 concentration agrees | familiarisation does shrink what a task needs, into specific layers | scale up: a cleaner LIBERO-GR00T that knows no task, more scenes, seeds; then continual learning and unlearning on the task layers |
| LIBERO-GR00T works with random units as well | tasks become easy after familiarisation, but not in specific layers | still a finding; the later plan uses low-budget adapters rather than a fixed layer set |
| Both starts succeed at top 2 | the budget is too coarse | add top 1, or low-rank (LoRA) changes inside a unit |
| Both fail at top 2 | the budget may be too small, or the learning rate too low for 2 units | rerun the top-2 runs at 3× the learning rate; read top 8 |
| No difference between the starts at any budget | familiarisation does not shrink what a task needs | stop this line; write up where GR00T's task changes go |

A task is judged only if both starts learned it with all 36 units (success at least 0.5); otherwise "within
0.1 of all 36" can hold at 0. With fewer than 2 judged tasks, nothing is decided and the all-units runs are
trained longer first. (Added after the smoke test, before any pilot result.)

**Limits of the pilot.** One seed, one scene, five check tasks (three for stage 3). LIBERO-GR00T knows its
five tasks, so "environment" here includes some task knowledge. Each start's ranking comes from its own
fine-tune on the same task, so each gets its best-case set; both get the same advantage.

## 8. Outputs

Each run keeps its config, the trainable weights it changed (fp32), its training and held-out loss log,
and its rollout results. Stage-2 runs also keep their per-unit change profile. The report builds:

- the per-unit change profiles (stage 2), base vs LIBERO-GR00T, per task;
- the concentration table and the overlap of top units across tasks and between starts;
- success vs budget (2, 8, 36) per task and start, with the swap and random controls;
- learning speed (500 / 1000 / 3000 steps) and held-out loss curves;
- the decision of section 7.

## 9. Order of work

1. **Code** (this repo): a trimmed copy of vla-unlearning's model, data, training and LIBERO evaluation
   code, without the unlearning methods. It reuses vla-unlearning's cluster environments, GR00T
   checkpoint and dataset on `/scratch` (no new setup). New parts: multi-task batches with equal task
   shares, the held-out split, trainable scopes (`default`, `units:<list>`), the per-unit change
   measurement, the run plan, and a resumable worker that runs two trainings at once on the card and
   rollouts on its 24 CPUs (on half a card: one training, 12 CPUs).
2. **CPU checks** on a laptop with a tiny stand-in for GR00T: scopes freeze exactly what they should,
   held-out demos never enter training, the change measurement gives 0 for an unchanged unit and the
   known value for a planted change, unit selection (top-k, swap, random) is deterministic, a killed run
   resumes to the same result.
3. **Smoke test** (one short job on the pilot's slice, about 2 h on `gpu_large`): 100-step trainings of
   each scope, 2-episode rollouts, one change measurement, a kill and resume. It records steps/s (one and
   two trainings at once), peak GPU memory and RAM, and seconds per episode. Section 6 is then re-sized.
4. **Pilot:** stages 1-3 in 48 h jobs on that slice, each queueing its successor until the plan is done.
5. **Report** (section 8).

## 10. Follow-up: training only the interface (added 14 Dec 2026, after the pilot's results)

**What the pilot showed** (88 of 88 items, one seed). LIBERO-GR00T passed its gate at 0.96 and scored 0 on every
check task before learning it.

| | F | G | I |
|---|---|---|---|
| Success at 500 steps, all units: base / LIBERO-GR00T | 0.02 / 0.40 | 0.66 / 0.92 | 0.18 / 0.82 |
| Success at 3000 steps, all units: base / LIBERO-GR00T | 0.88 / 0.96 | 1.00 / 1.00 | 1.00 / 0.98 |
| Top 2 units, 3000 steps: base / LIBERO-GR00T | 0.72 / 0.90 | 1.00 / 1.00 | 0.90 / 0.94 |
| Random 2 units, 3000 steps: LIBERO-GR00T | 0.90 | 1.00 | 0.94 |

LIBERO-GR00T learns faster, but both starts learn with 2 units, and random units do as well as the top 2. Section 7
gives "the budget is too coarse".

**Why this before top 1 or LoRA.** Every few-unit run also trains the interface, which is most of what it trains
(about 336M of 404M parameters at top 2) and was never tested alone. If the interface is enough by itself, the number
of units means nothing.

**Runs.** F and I (G is learned to 1.00 by every run), from base and from LIBERO-GR00T, with no unit trainable.
Everything else as in stage 2, snapshots at 500 and 1000 steps included: 4 trainings, 12 rollout evaluations.

**Reading.** Interface-only *works* if at 3000 steps it is at most 0.1 below the same start's all-units success (the
rule of section 7). F and I must agree; otherwise the result is mixed.

| From base | From LIBERO-GR00T | Reading |
|---|---|---|
| fails | works | supports the claim in its strongest form: once the environment is known, no unit has to change |
| works | works | the units are barely needed, so ranking them says little |
| fails | fails | units are needed, but which ones hardly matters: compare budgets at 500 steps, not 3000 |
| works | fails | unexpected: look at the runs before concluding anything |

The report also tabulates the held-out loss curves that every run already logged.

## 11. Follow-up: base with random pairs (added 14 Dec 2026, before any result of section 10)

**Why.** On F, LIBERO-GR00T's pair did better than base's pair from both starts (from base 0.86 against 0.72, from
LIBERO-GR00T 0.90 against 0.76). Either LIBERO-GR00T's ranking points at the layers the task needs, or base's ranking
points at poor ones and most other pairs would do. From LIBERO-GR00T a random pair did as well as its top pair; base
was never trained with one.

**Runs.** F and I from base, with three random pairs each, as the 2-unit runs of section 5: 6 trainings, 6 rollout
evaluations. The seeds are fixed in the code, and the first pair of each task is the one LIBERO-GR00T trained with in
the pilot.

| Task | Pair 1 | Pair 2 | Pair 3 |
|---|---|---|---|
| F | DiT 14, 24 | DiT 26, LLM 12 | DiT 15, 26 |
| I | DiT 12, 14 | DiT 3, 16 | DiT 10, 24 |

**Reading**, per task, with the mean of the three random pairs:

| Random pairs from base | Reading | On F |
|---|---|---|
| more than 0.1 below LIBERO-GR00T's pair | LIBERO-GR00T's pair is better than random | mean below 0.76 |
| more than 0.1 above base's pair | base's pair is worse than random | mean above 0.82 |
| neither | no clear difference | 0.76 to 0.82 |

F is the main test. On I base's pair has 0.90 and LIBERO-GR00T's 1.00, so I can show the first reading but not the
second. Three pairs cannot prove a ranking: if the random pairs differ much among themselves, more are needed.

**Results of sections 10 and 11** (116 of 116 items). The interface alone reached 0.62 (F) and 0.60 (I) from base, 0.78
and 0.68 from LIBERO-GR00T: it fails from both starts, so units are needed. Random pairs from base averaged 0.75 on F
against 0.86 for LIBERO-GR00T's pair (better than random, 2 of 150 episodes past the limit), and 0.99 on I against 1.00
(no difference).

## 12. Follow-up: what a new task costs the old ones (added after the results of sections 10 and 11)

**Why.** Almost any two units can learn one task, so success on that task cannot tell the units apart. They may still
differ in what learning there destroys. LIBERO-GR00T's units DiT 0, LLM 14 and LLM 15 are its top 3 on all five check
tasks; the hypothesis is that they hold task information, and that learning there keeps old tasks better than learning
in random units. The opposite is possible too: every task uses these units, so changing them may hurt all tasks.

**Runs.** No training. LIBERO-GR00T after it learned F or I with all units, its own pair, base's pair, the random pair of
section 5, or only the interface (10 finished models), each rolled out on A, B, D, E and J: 50 task evaluations.

**Reading.** The mean success on the five old tasks, LIBERO-GR00T's pair against the random pair (before: 0.96). F and I
must agree.

| LIBERO-GR00T's pair keeps | Reading |
|---|---|
| more, by more than 0.1 | supports the hypothesis: learn new tasks in these units |
| less, by more than 0.1 | the opposite: old tasks depend on these units, so protect them |
| about the same | the choice of units does not matter for forgetting either |
| nothing, and neither does the random pair (both below 0.1) | cannot be compared: continual learning needs a frozen interface, replay, or both |

There is one random pair per task here, and the interface trained in all of these runs: the interface-only row shows how
much forgetting it causes by itself.

## 13. Follow-up: pairs with the interface frozen (added with section 12)

**Why.** The interface trained in every few-unit run and reaches 0.6 to 0.8 by itself, so it may have covered for poor
pairs. With it frozen, the pairs have to learn the task on their own.

**Runs.** F and I from LIBERO-GR00T, whose interface already knows this robot (base's does not, so base is left out).
Interface frozen, and trained: all 36 units (the reference), LIBERO-GR00T's pair, base's pair, or the three random pairs
of section 11. The pairs are those of the earlier runs, so each compares directly with its version with the interface.
12 trainings as in stage 2, rolled out at 500, 1000 and 3000 steps (36 task evaluations), and the change of every unit
in the two all-units runs.

**Reading**, at 3000 steps; 500 and 1000 only describe speed. A task counts only if all 36 units reach 0.5 on it.

| LIBERO-GR00T's pair against the mean of the three random pairs | Reading |
|---|---|
| more than 0.1 better on F and I | supports the hypothesis: these units hold the task best, and the interface was hiding it |
| on one of them only | partly supported; needs a second seed |
| on neither | not supported, even without the interface's help |

Two more readouts, without a threshold: whether the gap between the same three pairs (LIBERO-GR00T's, base's, random 1)
is wider than with the interface training, and whether DiT 0, LLM 14 and LLM 15 still change most when the interface
cannot. If they do not, the pilot's ranking depended on the interface.

**Results of sections 12 and 13** (176 of 176 items). After learning F every model lost all five old tasks, even the
one that trained only the interface; after learning I, LIBERO-GR00T's pair kept 0.25 on average, the random pair 0.10
and base's pair 0.09 (mixed: F and I disagree). With the interface frozen, all 36 units still learned F (0.92) and I
(0.98), and at 3000 steps LIBERO-GR00T's pair was no better than random pairs (not supported). It learned I faster (0.76
at 500 steps against 0.38 to 0.54), and so did every pair with an LLM layer on both tasks. DiT 0, LLM 14 and LLM 15
still change most with the interface frozen.

## 14. Follow-up: what the pairs alone cost the old ones (added after the results of sections 12 and 13)

**Why.** Section 12 cannot tell the pairs apart where it matters: the interface trained there too, and training it alone
wiped out the old tasks. With the interface frozen, only the two units change, so any loss on the old tasks is theirs.

**Runs.** No training. The 12 finished models of section 13 (F and I; all 36 units, LIBERO-GR00T's pair, base's pair,
the three random pairs), each rolled out on A, B, D, E and J: 60 task evaluations.

**Reading.** The mean success on the five old tasks of LIBERO-GR00T's pair against the average of the three random
pairs (before: 0.96). F and I must agree.

| LIBERO-GR00T's pair keeps | Reading |
|---|---|
| more, by more than 0.1 | supports the hypothesis: learn new tasks in these units |
| less, by more than 0.1 | the opposite: old tasks depend on these units, so protect them |
| about the same | the choice of units does not change what is forgotten |
| nothing, and neither does any random pair (all below 0.1) | two units are enough to overwrite the old tasks: continual learning needs replay |

Without a threshold: the random pair with an LLM layer on F (DiT 26, LLM 12) is as large as LIBERO-GR00T's pair. If it
keeps as much, the effect may belong to LLM layers or to size rather than to these units; on I no random pair has one.
