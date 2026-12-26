Stage 1: NO-GO

TASK-047, 2026-12-26. Rule of [README.md](README.md) section 4, applied by `scripts/aggregate_rq.py --stage S1`; full tables (with achievement rates): [TABLES_S1.md](TABLES_S1.md).
Nothing was dropped and no amendment was made after stage 1 started. Protocol `EP-A-tuning`, role `tune`, no gate id: **no gate is claimed**.

**The learner carries none of the architecture's own parts.** RQ is a pure model-free off-policy recurrent Q-learner (no 4th/5th-idea module, no candidate tokens, no beam search, no world
model). This result says nothing about the proposed architecture, for or against.

## Rule applied

Best configuration by mean `reward_pct` over seeds 7500-7501: **Q2** (`gru256+ln+skip+rq_u32+reset+tp1`).

| line | needed | Q2 (unrounded) | met |
|---|---|---|---|
| mean `reward_pct` | >= 54.0 | 36.434662 | no |
| mean `score_pct` | > 16.77 | 7.944840 | no |

The control C0 (GRU-TP, same seeds and lane) has 49.467 / 20.582. No stage 2, no final block, no job files: later tasks of the plan record "not run".

The score line 16.77 is `MFRL_best`, Dedieu et al. 2025, arXiv 2502.01591v3, Table 1. It uses the image observation, ours is symbolic.

## Every seed

999,424 env steps per run, 256 evaluation episodes, test seed = train seed. Wall s is the run's own `wall_seconds`.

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

## Contrasts

**2 seeds: every effect below is suggested at most, never shown.** The differences are paired by seed; the configurations were not tuned one by one.

### Update-to-data ratio

| contrast | reward_pct per seed | mean ± SE | score_pct per seed | mean ± SE |
|---|---|---|---|---|
| 128 vs 32, resets on, aux on (Q1 - Q2) | -2.575 / -4.439 | -3.507 ± 0.932 | -1.216 / +0.878 | -0.169 ± 1.047 |
| 128 vs 32, resets on, aux off (Q4 - Q7) | -7.706 / -6.410 | -7.058 ± 0.648 | -2.350 / -1.087 | -1.719 ± 0.631 |
| 128 vs 32, resets off, aux on (Q3 - Q6) | -5.398 / -4.812 | -5.105 ± 0.293 | -1.801 / -1.119 | -1.460 ± 0.341 |
| 32 vs 8, resets off, aux on (Q6 - Q5) | +0.799 / -0.746 | +0.027 ± 0.772 | +0.089 / -0.250 | -0.080 ± 0.170 |
| 128 vs 8, resets off, aux on (Q3 - Q5) | -4.599 / -5.558 | -5.078 ± 0.479 | -1.712 / -1.370 | -1.541 ± 0.171 |

Suggested: U = 128 is no better than U = 32 (lower mean reward_pct in all three pairs), and without resets U = 32 is about level with U = 8. More replay did not buy more here.

### Resets (on minus off)

| contrast | reward_pct per seed | mean ± SE | score_pct per seed | mean ± SE |
|---|---|---|---|---|
| U = 128, aux on (Q1 - Q3) | +11.026 / +11.133 | +11.080 ± 0.053 | +3.299 / +4.660 | +3.979 ± 0.681 |
| U = 32, aux on (Q2 - Q6) | +8.203 / +10.760 | +9.482 ± 1.278 | +2.713 / +2.663 | +2.688 ± 0.025 |
| U = 32, aux off (Q7 - Q8) | +11.062 / +11.399 | +11.230 ± 0.169 | +3.726 / +2.670 | +3.198 ± 0.528 |

Suggested: resets help at both ratios. Training return (mean episode return, from the result files) before the last reset and at the end of training, seeds 7500 / 7501; it selects nothing:

| id | before collection 147 | at the end |
|---|---|---|
| Q1 | 4.75 / 4.66 | 6.35 / 6.25 |
| Q2 | 4.70 / 5.03 | 6.83 / 7.07 |
| Q4 | 3.94 / 3.88 | 5.12 / 5.28 |
| Q7 | 4.74 / 4.52 | 6.94 / 6.23 |

The return at the end is above the one before the last reset in all four, so no missing recovery is seen.

### Auxiliary (on minus off)

| contrast | reward_pct per seed | mean ± SE | score_pct per seed | mean ± SE |
|---|---|---|---|---|
| U = 128, resets on (Q1 - Q4) | +6.001 / +5.895 | +5.948 ± 0.053 | +1.306 / +3.132 | +2.219 ± 0.913 |
| U = 32, resets on (Q2 - Q7) | +0.870 / +3.924 | +2.397 ± 1.527 | +0.171 / +1.166 | +0.669 ± 0.498 |
| U = 32, resets off (Q6 - Q8) | +3.729 / +4.563 | +4.146 ± 0.417 | +1.184 / +1.174 | +1.179 ± 0.005 |

Suggested: the auxiliary helps (all six per-seed reward_pct differences are positive).

## Wall times, failures, session hours

| kernel | jobs | job seconds, as printed by the runner | kernel wall |
|---|---|---|---|
| `t047-s1a` | Q1, C0 | Q1 1,830 / 1,770; C0 427 / 425 | 2,327 s |
| `t047-s1b` | Q3, Q2, Q6, Q5 | Q3 1,789 / 1,786; Q2 630 / 628; Q6 626 / 626; Q5 335 / 328 | 3,463 s |
| `t047-s1c` | Q4, Q7, Q8 | Q4 1,679 / 1,754; Q7 593 / 608; Q8 586 / 583 | 3,061 s |

* **Failures: none.** All 18 stage-1 jobs ended with `rc=0`; no run was repeated.
* **Session hours used by stage 1: 2.46 h** (8,851 s of kernel wall, from the last time stamp of each kernel log) against a projected 2.53 h (0.65 h first kernel, measured; 1.83 h of runs and 0.05 h of setup for the other two; [S1_PROJECTION.md](S1_PROJECTION.md)).
* The projection for stage 1 + stage 2 + final block was 6.91 h; stage 2 and the final block are not run. The quota was last read after the first kernel (0.65 h used of 30 h); it was not read again.
* The smoke kernel (1,028 s, 0.29 h) ran before the quota reset and is not in the 2.46 h.

## What does not follow

* Not "replay cannot reach G1.2": this covers this learner, these untuned settings and U <= 128.
* Not "PPO is better than off-policy learning": learner, compute, batch size and target rule all differ. RQ had 8 to 128 trained transitions per real one against C0's 4.
* Stage 2 did not run, so 2-seed means are all there is. The gap of the best configuration to the 54.0 line is 17.6 reward_pct; the two seeds of a configuration differ by at most 1.85 here. (Corrected 2026-12-26 by the audit: the text called the gap large against the 10-20 between seeds that `STATE.yaml` records for older arms. 17.6 lies inside that range.)

## Left undone

* The results are not ingested into MLflow and have no LFS copies in `output/phase1/rq_t047/`. (Update 2026-12-26, close-out: both are done. The six files of Q4, Q7 and Q8 had in fact been ingested already, under wrong source keys; see RESULTS.md, "Failures, amendments, deviations".)
