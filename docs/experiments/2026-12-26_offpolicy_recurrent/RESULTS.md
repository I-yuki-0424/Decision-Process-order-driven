**NO-GO at stage 1: no G1.2 run was made, and no gate is claimed.**

# Results: off-policy recurrent Q-learner (RQ) for G1.2 (TASK-20261226-047, closed 2026-12-26)

The best of eight configurations, Q2, reaches 36.43 `reward_pct` and 7.94 `score_pct` (2 seeds). The lines were 54.0 and 16.77. The PPO control C0 (GRU-TP) has 49.47 / 20.58 on the same seeds.

**This was a baseline gate attempt. RQ contains none of the architecture's own parts**: no 4th/5th-idea module, no candidate tokens, no beam search, no world model.
The result says nothing about the proposed architecture, for or against.

**Next step (exactly one):** the owner decides whether G1.2 is pursued further, and no G1.2 run starts before that.

Pre-registration: [README.md](README.md). Audit: [RELIABILITY.md](RELIABILITY.md). Stage report with all contrasts: [STAGE1.md](STAGE1.md). Tables from the files, with achievement rates: [TABLES_S1.md](TABLES_S1.md).

## Stages

| stage | outcome |
|---|---|
| code review and 100k smoke | passed: the learner beats the random policy on three seeds ([REVIEW.md](REVIEW.md), [SMOKE.md](SMOKE.md)) |
| stage 1, seeds 7500-7501 | **NO-GO** |
| stage 2, seeds 7510-7513 | not run |
| final block, seeds 192-201 / 574-583 | not run; this task did not use these seeds |
| L0, lane check on the PC | deferred, not run |

| stage-1 line | needed | Q2, unrounded | met |
|---|---|---|---|
| mean `reward_pct` | >= 54.0 | 36.434662 | no |
| mean `score_pct` | > 16.77 | 7.944840 | no |

16.77 is `MFRL_best` of Dedieu et al. 2025, arXiv 2502.01591v3, Table 1. It uses the image observation; ours is symbolic.

## Every seed

Protocol `EP-A-tuning`, no gate id, 999,424 env steps per run, 256 evaluation episodes (none censored), Tesla T4 on Kaggle.
U = trained transitions per new real transition. "aux" is the transition-prediction auxiliary. Wall s is the run's own time.

| id | U | resets | aux | seed | reward_pct | score_pct | wall s |
|---|---|---|---|---|---|---|---|
| Q1 | 128 | on | on | 7500 | 32.937 | 6.872 | 1827 |
| Q1 | 128 | on | on | 7501 | 32.919 | 8.679 | 1766 |
| Q2 | 32 | on | on | 7500 | 35.511 | 8.088 | 626 |
| Q2 | 32 | on | on | 7501 | 37.358 | 7.802 | 625 |
| Q3 | 128 | off | on | 7500 | 21.911 | 3.574 | 1785 |
| Q3 | 128 | off | on | 7501 | 21.786 | 4.020 | 1782 |
| Q4 | 128 | on | off | 7500 | 26.935 | 5.567 | 1676 |
| Q4 | 128 | on | off | 7501 | 27.024 | 5.548 | 1750 |
| Q5 | 8 | off | on | 7500 | 26.509 | 5.285 | 332 |
| Q5 | 8 | off | on | 7501 | 27.344 | 5.389 | 325 |
| Q6 | 32 | off | on | 7500 | 27.308 | 5.375 | 622 |
| Q6 | 32 | off | on | 7501 | 26.598 | 5.139 | 624 |
| Q7 | 32 | on | off | 7500 | 34.641 | 7.917 | 591 |
| Q7 | 32 | on | off | 7501 | 33.434 | 6.635 | 605 |
| Q8 | 32 | off | off | 7500 | 23.580 | 4.191 | 584 |
| Q8 | 32 | off | off | 7501 | 22.035 | 3.965 | 580 |
| C0 | 4 epochs | - | on | 7500 | 49.077 | 20.425 | 423 |
| C0 | 4 epochs | - | on | 7501 | 49.858 | 20.739 | 422 |

`params_total` / `params_deployed`: 1,121,237 / 879,763 with the auxiliary, 879,763 / 879,763 without, 1,254,358 / 879,763 for C0. The untrained target copy of RQ (879,763) is not in the total.

Means (SE = sample standard deviation / sqrt(n); with 2 seeds it only says how close the two are):

| id | n | reward_pct | score_pct |
| --- | --- | --- | --- |
| Q1 | 2 | 32.928 ± 0.009 | 7.776 ± 0.904 |
| Q2 | 2 | 36.435 ± 0.923 | 7.945 ± 0.143 |
| Q3 | 2 | 21.848 ± 0.062 | 3.797 ± 0.223 |
| Q4 | 2 | 26.980 ± 0.044 | 5.557 ± 0.009 |
| Q5 | 2 | 26.926 ± 0.417 | 5.337 ± 0.052 |
| Q6 | 2 | 26.953 ± 0.355 | 5.257 ± 0.118 |
| Q7 | 2 | 34.038 ± 0.604 | 7.276 ± 0.641 |
| Q8 | 2 | 22.807 ± 0.772 | 4.078 ± 0.113 |
| C0 | 2 | 49.467 ± 0.391 | 20.582 ± 0.157 |

## Paired differences to C0 of the same seed

| id | reward_pct per seed | mean ± SE | score_pct per seed | mean ± SE |
|---|---|---|---|---|
| Q1 - C0 | -16.140 / -16.939 | -16.539 ± 0.400 | -13.553 / -12.059 | -12.806 ± 0.747 |
| Q2 - C0 | -13.565 / -12.500 | -13.033 ± 0.533 | -12.337 / -12.937 | -12.637 ± 0.300 |
| Q3 - C0 | -27.166 / -28.072 | -27.619 ± 0.453 | -16.852 / -16.719 | -16.785 ± 0.066 |
| Q4 - C0 | -22.141 / -22.834 | -22.488 ± 0.346 | -14.859 / -15.191 | -15.025 ± 0.166 |
| Q5 - C0 | -22.567 / -22.514 | -22.541 ± 0.027 | -15.140 / -15.350 | -15.245 ± 0.105 |
| Q6 - C0 | -21.768 / -23.260 | -22.514 ± 0.746 | -15.051 / -15.600 | -15.325 ± 0.275 |
| Q7 - C0 | -14.435 / -16.424 | -15.430 ± 0.994 | -12.508 / -14.103 | -13.306 ± 0.798 |
| Q8 - C0 | -25.497 / -27.823 | -26.660 ± 1.163 | -16.234 / -16.774 | -16.504 ± 0.270 |

## What the runs support

From the audit. "Suggested" means the data point that way but do not settle it.

* **Tested:** none of the eight configurations reaches the lines. The best single run of all 16 has 37.36 `reward_pct`; the best single `score_pct` is 8.68.
* **Tested:** RQ is below C0. All 16 paired differences are negative on both metrics. The cause is not shown.
* **Suggested (2 seeds):** resets help this learner (+9.5 to +11.2 `reward_pct` in three pairs), the auxiliary helps (+2.4 to +5.9), and U = 128 is worse than U = 32 (-3.5 to -7.1).
* **Observed:** RQ stops at the wood stage. It collects stone in 0.0-7.4 % of the episodes, C0 in 80.7 %. The reason is not shown.

**Limits**

* This covers one untuned learner with U up to 128. It does not show that replay cannot reach G1.2.
* It does not show that PPO is better than off-policy learning: learner, compute, batch size, target rule and tuning history all differ. RQ had more compute per run, C0 far more earlier tuning.
* The training return of Q2 and Q7 was still rising at the end. Longer training was not tested.
* No trained parameters were kept, so no evaluation can be repeated.

**Grounds:** the audit recomputed all numbers with separate code. It found no violation that touches the result and no wrong result number. It corrected four statements in the reports.

## Cost

Kaggle session hours, 2 x T4, two runs at a time, queue not counted:

| part | estimate before any run | projection after first timings | actual |
|---|---|---|---|
| smoke | not estimated | - | 0.29 |
| stage 1 | 4.9 (up to 6.7) | 2.53 | **2.46** |
| stage 2 | 2.4 | 1.24 | not run |
| final block | 6.1 | 3.09 | not run |
| **sum** | 13.5 (up to 18.2) | 6.91 with setup, without smoke | **2.75** |

| run | estimate | actual wall |
|---|---|---|
| U = 128 | 66 min | 28-30 min |
| U = 32 | 20 min | 10 min |
| U = 8 | 9 min | 5-6 min |
| C0 | 7 min | 7 min |

The first estimate assumed 60 ms per optimiser step; about 26 ms was measured.

## L0

Not run. The owner's PC setting was `PC half: no GPU, CPU and RAM up to 50%` in all 19 read-outs over 180 min, so no GPU job was allowed ([L0.md](L0.md)).
The doubt from TASK-046 stays open: whether the 1:1 oracle differs between the PC and Kaggle because of the lane or the seeds. It does not affect this verdict.

## Failures, amendments, deviations

* **Failed runs: none.** All 18 stage-1 jobs and the smoke jobs ended with `rc=0`, each run once.
* **Amendments: one**, A1, before the smoke: two more smoke runs and a memory and speed probe. No configuration was dropped.
* **Deviation:** README section 4 calls the control's runner unchanged. It had gained the option `--gate-id` before any run, which only checks and records the id.
* **MLflow:** the stage-1 task had already ingested its six files (Q4, Q7, Q8) under wrong source keys, although STAGE1.md and the audit say that nothing was ingested. At close-out these six entries were
  soft-deleted (restorable) and all 18 files were ingested once under `phase1/rq_t047/S1/`.

## Open owner decisions

1. **G1.1:** does the second-attempt pass of GRU-TP close the gate? Phase 1 cannot close without this ruling.
2. **`rs0`:** is this reward coefficient admissible under P5?
3. **Broker record `kaggle/main`:** still refused; it needs a new value. The Kaggle lane works without it.

## Files

Results: [results/S1/](results/S1/), copies in `output/phase1/rq_t047/S1/` (LFS). MLflow: experiment `phase-1`, models `Base_O03_D00_S00` to `S07`, and `Base_O02_D04_S00` for C0. Smoke files are diagnostics: not copied, not ingested.
