Smoke: PASS

# RQ smoke, round 1 of at most 3 (TASK-047 r3, 2026-12-26)

**The learner may go to 1M steps.** No defect was found, no source file and no registered setting was changed. U = 128 stays: a 1M run is projected at 31-35 min, far below the 90 min limit.

These are diagnostics (role `diag`, protocol `diag-rq-smoke`), never results. **RQ after 98,304 steps is clearly weaker than GRU-TP at this length** (19.74 / 3.17 on one other seed, same lane). The smoke shows that the code learns, not that the method is good.

Kernel `bfloat16/dpod-t047-smoke` (private, 2 x T4), commit `848a8b2`, files in [results/SMOKE/](results/SMOKE/). Additions to the registered smoke: README amendment A1.

## Runs

98,304 env steps each, evaluation on 256 first episodes. "Random" is the uniform-random policy under the same evaluator, seed and number of envs.

| run | U | reset | optimiser steps | `reward_pct` | random | `score_pct` | random | beats random |
|---|---|---|---|---|---|---|---|---|
| Q1 s7590 | 128 | after c = 12 | 5,120 | 15.11 | 11.26 | 2.60 | 1.71 | yes |
| Q1 s7591 | 128 | after c = 12 | 5,120 | 14.19 | 10.78 | 2.56 | 1.69 | yes |
| Q1 s7592 | 128 | after c = 12 | 5,120 | 15.78 | 11.17 | 2.74 | 1.86 | yes |
| Q2 s7590 | 32 | after c = 12 | 1,280 | 13.97 | 11.26 | 2.21 | 1.71 | yes |
| Q5 s7590 | 8 | off | 320 | 12.02 | 11.26 | 1.89 | 1.71 | yes, narrowly |

**Q5 passes only narrowly.** The margin is 0.76 on one seed. The evaluation noise is about 0.25-0.3 per value (treating achievements as independent, which probably understates it). It had 320 optimiser steps, so this says little about U = 8 at 1M steps.

## Checks

| check | outcome |
|---|---|
| files | all 5 result files pass `validate()`, `gate_id` null |
| counts | env steps 98,304 measured; optimiser steps as in the table; `params_total` 1,121,237, deployed 879,763, target copy 879,763, as registered |
| finite | all losses, gradient norms and Q values are finite in every collection that trains, also after the reset. The `nan` in collections 1-4 of the logs means "no optimiser step yet" |
| reset | Q loss rises at the reset and falls again (Q1 s7590: 0.013, 0.032, 0.014 at the end). Training return, mean of 10 collections, before the reset and at the end: 1.61 to 2.39, 1.75 to 2.62, 1.78 to 2.58 (Q1), 2.06 to 2.16 (Q2) |
| observations | every value decodes exactly (the run stops otherwise), also over the 999,424 steps of the probe |
| memory | full 999,424-step buffer allocated and filled on a T4: 0.20 GB; peak of the learner 0.56 GB of 11.7 GB |
| Q scale | plausible, not divergent, but too high at U = 128; see below |

**Q scale.** The mean of the largest Q is compared with reward per step / (1 - gamma) from the training episodes. This is a rough yardstick: it ignores that returns stop at episode ends.

| run | collections 8-12: largest Q / yardstick | collections 20-24: largest Q / yardstick |
|---|---|---|
| Q1 (three seeds) | 0.94-1.02 / 0.31-0.36 | 0.88-1.00 / 0.50-0.57 |
| Q2 | 0.37 / 0.43 | 0.44 / 0.49 |
| Q5 | 0.19 / 0.44 | 0.25 / 0.39 |

* At U = 128 Q is about 3 times too high before the reset and about 2 times at the end. During that first phase the training return also fell back to about the random level (s7590: 2.24 at c = 7, 1.19 at c = 11).
* This fits overestimation and overfitting on a small early buffer, which the README names as a risk. It is a property of the method at this ratio, not code that departs from the registration, so nothing was changed. **It is a warning for Q3**, which has U = 128 without resets.

## Time

Compilation and steady state are separated by the log of every collection and by the probe `scripts/adhoc/probe_rq_fullsize.py` (full buffer, one T4).

| | U = 8 | U = 32 | U = 128 |
|---|---|---|---|
| one learning phase, full buffer | 0.41 s | 1.63 s | 6.64 s |
| per optimiser step | 25.8 ms | 25.5 ms | 25.9 ms |
| smoke log, seconds per collection from c = 6 to 24 | 0.78 | 2.0 | 7.0-7.3 |

Same for all levels: collection 0.31 s; refresh over the full buffer 1.31 s; compilation about 62 s for collection (it compiles twice) and 5-7 s for learning; 139-163 s after training for two evaluations (own and random) with their compilation.

**Projection for one run at 999,424 steps:** 62 s + learning compilation + 244 x 0.31 s + 240 phases + 20 s of refreshes + evaluation. Lower value: one evaluation counted as half of the measured 163 s. Upper value: the full 163 s, plus 10 %. (Corrected 2026-12-26 by the audit: was 165 s; the projections do not change.)

| configuration | U | projected min per 1M run | registered estimate |
|---|---|---|---|
| Q1, Q3, Q4 | 128 | 31-35 | 66 (46-92) |
| Q2, Q6, Q7, Q8 | 32 | 11-13 | 20 (15-27) |
| Q5 | 8 | 6-8 | 9 (8-10) |
| C0 | - | 7-8 (measured in TASK-046: 400-437 s over four seeds) | 7 |

Resets and the auxiliary were not timed apart. All timings include the auxiliary, so Q4, Q7 and Q8 should not be slower. A reset adds one refresh, about 1 s.

**Session hours** (two runs at a time, 90 s setup per kernel, queue not counted):

| block | best configuration has U = 128 | U = 32 | U = 8 |
|---|---|---|---|
| stage 1, all 16 + 2 runs, two kernels | 2.5-3.0 | same | same |
| stage 2, 4 + 4 runs | 1.3-1.5 | 0.6-0.7 | 0.5-0.6 |
| final block, 10 + 10 runs | 3.2-3.6 | 1.5-1.8 | 1.1-1.4 |
| **sum** | **7.0-8.1** | 4.7-5.5 | 4.1-4.9 |

This fits the 30 h weekly quota, so the quota rule should not drop any configuration. The registered check after the first stage-1 kernel still applies.

## Budget used

* 5 of at most 9 smoke runs, 1 of 3 rounds: 491,520 env steps for training, plus 999,424 random steps in the probe (a few timing phases ran on them; nothing was kept or evaluated).
* Kernel wall time about 17 min (0.3 session hours). The remaining quota was not read. This time, the kernel started without a queue.
* Not ingested into MLflow, as with the TASK-046 smoke. Not checked: a full 1M run, and two kernels in parallel.
