# Phase 5, G5.2 screening: results

TASK-20261230-052, 2026-12-30, second version. It replaces the version without a reading, which stays in the git history. Rules: [README.md](README.md), fixed before any run, with three amendments made before the 50 runs.

**A diagnostic on tuning seeds.** No gate run, no gate id, no line set. The numbers are not comparable with papers, block Z or the pre-check runs.

## Main result

**No. The learned check did not win back the loss from committing, neither with 2 nor with 4 actions.** The agents with the check were no better than agents that commit by a coin. They stayed 10.5 (k = 2) and 14.4 (k = 4) points of `reward_pct` below the agent that decides at every step. The margin of the proposed gate is at most 2.0 points.

| term | meaning |
|---|---|
| commit | the agent carries out k actions chosen in advance, without looking in between |
| k | number of actions per commit, 2 or 4 |
| f | share of env steps carried out under a commit; target 0.52 |
| P0 | control, decides at every step |
| R (R2, R4) | commits when a coin says so |
| L (L2, L4) | same agent as R, but commits when a learned check predicts little harm |
| harm | how much a looking agent would disagree with the actions fixed in advance (KL divergence); not lost reward |

**Registered readings**, `reward_pct`, 10 seeds, paired by seed. In brackets: mean - 2 SE to mean + 2 SE.

| reading | k = 2 | k = 4 |
|---|---|---|
| 1. Does the check help? L - R | **TOO SMALL**: -1.532 (-2.613 to -0.452) | **TOO SMALL**: -0.112 (-1.015 to +0.792) |
| f of L and R, read with 1 and 2 | 0.5070 and 0.5191, R - L = +0.0121 (limit 0.02) | 0.5022 and 0.5156, R - L = +0.0133 (limit 0.02) |
| 2. Is the 2.0-point margin in reach? L - P0 | **OUTSIDE**: -10.485 (-12.063 to -8.906) | **OUTSIDE**: -14.395 (-15.492 to -13.298) |
| 3. Would a gate be worth running? L - P0 | **NOT JUSTIFIED** (same numbers, limit -0.58) | **NOT JUSTIFIED** (same numbers, limit -0.58) |
| 4. Share of the loss won back (no label) | -0.171 | -0.008 |
| R - P0 (no label) | -8.952 (-9.932 to -7.973) | -14.283 (-15.349 to -13.217) |

* TOO SMALL means: a gain of 2.0 points or more is excluded by the 2 SE rule.
* "f not matched" does not apply: L is less than 0.02 below R. No arm is over the size limit.
* **k = 2, post hoc:** the whole range of L - R lies below 0, so L2 was probably worse than R2. The registered rules have no label for this.

## Every seed

### reward_pct

| seed | P0 | R2 | L2 | R4 | L4 | R2 - P0 | L2 - P0 | R4 - P0 | L4 - P0 | L2 - R2 | L4 - R4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8100 | 46.91 | 40.48 | 40.77 | 35.46 | 34.85 | -6.43 | -6.14 | -11.45 | -12.06 | +0.28 | -0.60 |
| 8101 | 48.76 | 41.18 | 40.36 | 36.40 | 36.10 | -7.58 | -8.40 | -12.36 | -12.66 | -0.82 | -0.30 |
| 8102 | 50.27 | 39.65 | 38.16 | 36.03 | 33.66 | -10.62 | -12.11 | -14.24 | -16.60 | -1.49 | -2.36 |
| 8103 | 49.86 | 39.42 | 41.14 | 36.77 | 34.66 | -10.44 | -8.72 | -13.09 | -15.20 | +1.72 | -2.11 |
| 8104 | 48.33 | 39.75 | 37.39 | 33.54 | 35.26 | -8.58 | -10.94 | -14.79 | -13.07 | -2.36 | +1.72 |
| 8105 | 51.10 | 41.44 | 38.99 | 33.77 | 33.72 | -9.66 | -12.11 | -17.33 | -17.38 | -2.45 | -0.05 |
| 8106 | 48.01 | 40.13 | 38.17 | 33.68 | 34.30 | -7.88 | -9.84 | -14.33 | -13.71 | -1.95 | +0.62 |
| 8107 | 49.17 | 40.64 | 39.81 | 34.64 | 33.81 | -8.52 | -9.36 | -14.52 | -15.36 | -0.83 | -0.83 |
| 8108 | 51.23 | 39.81 | 36.40 | 35.37 | 36.72 | -11.42 | -14.83 | -15.86 | -14.51 | -3.41 | +1.35 |
| 8109 | 49.86 | 41.46 | 37.45 | 35.00 | 36.45 | -8.40 | -12.41 | -14.86 | -13.41 | -4.01 | +1.46 |
| **mean** | 49.35 | 40.40 | 38.86 | 35.07 | 34.95 | -8.95 | -10.48 | -14.28 | -14.39 | -1.53 | -0.11 |
| **SD** | 1.38 | 0.76 | 1.60 | 1.15 | 1.14 | 1.55 | 2.50 | 1.69 | 1.73 | 1.71 | 1.43 |
| **SE** | 0.44 | 0.24 | 0.51 | 0.36 | 0.36 | 0.49 | 0.79 | 0.53 | 0.55 | 0.54 | 0.45 |

### score_pct (decides nothing)

| seed | P0 | R2 | L2 | R4 | L4 | R2 - P0 | L2 - P0 | R4 - P0 | L4 - P0 | L2 - R2 | L4 - R4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8100 | 19.79 | 13.58 | 13.73 | 11.05 | 11.30 | -6.21 | -6.06 | -8.75 | -8.50 | +0.15 | +0.25 |
| 8101 | 19.78 | 15.31 | 14.05 | 11.98 | 11.35 | -4.47 | -5.73 | -7.81 | -8.43 | -1.26 | -0.63 |
| 8102 | 20.92 | 13.74 | 13.79 | 11.10 | 9.90 | -7.18 | -7.13 | -9.82 | -11.02 | +0.05 | -1.20 |
| 8103 | 22.49 | 13.45 | 15.65 | 11.54 | 10.60 | -9.04 | -6.84 | -10.95 | -11.89 | +2.20 | -0.94 |
| 8104 | 19.14 | 13.55 | 13.17 | 9.35 | 10.74 | -5.59 | -5.97 | -9.79 | -8.40 | -0.38 | +1.39 |
| 8105 | 23.11 | 14.73 | 13.57 | 10.42 | 11.22 | -8.38 | -9.54 | -12.69 | -11.89 | -1.16 | +0.80 |
| 8106 | 20.61 | 13.69 | 11.82 | 10.33 | 11.33 | -6.92 | -8.79 | -10.28 | -9.28 | -1.87 | +1.00 |
| 8107 | 20.81 | 12.97 | 12.96 | 10.93 | 9.78 | -7.84 | -7.85 | -9.88 | -11.04 | -0.01 | -1.15 |
| 8108 | 22.28 | 13.29 | 11.15 | 11.09 | 12.45 | -8.99 | -11.13 | -11.18 | -9.82 | -2.14 | +1.36 |
| 8109 | 22.16 | 14.79 | 12.70 | 10.93 | 11.71 | -7.37 | -9.46 | -11.23 | -10.45 | -2.09 | +0.78 |
| **mean** | 21.11 | 13.91 | 13.26 | 10.87 | 11.04 | -7.20 | -7.85 | -10.24 | -10.07 | -0.65 | +0.17 |
| **SD** | 1.34 | 0.76 | 1.24 | 0.72 | 0.81 | 1.47 | 1.82 | 1.38 | 1.38 | 1.34 | 1.05 |
| **SE** | 0.42 | 0.24 | 0.39 | 0.23 | 0.26 | 0.47 | 0.58 | 0.43 | 0.44 | 0.42 | 0.33 |

`score_pct` shows the same picture against P0. For L - R its range includes 0 at both k.

### Share won back (reading 4)

| seed | k = 2 | k = 4 |
|---|---|---|
| 8100 | 0.044 | -0.053 |
| 8101 | -0.108 | -0.024 |
| 8102 | -0.140 | -0.166 |
| 8103 | 0.165 | -0.161 |
| 8104 | -0.275 | 0.116 |
| 8105 | -0.254 | -0.003 |
| 8106 | -0.248 | 0.043 |
| 8107 | -0.098 | -0.057 |
| 8108 | -0.299 | 0.085 |
| 8109 | -0.478 | 0.098 |

The value for all seeds is the ratio of the means, not the mean of this column.

## Share of committed steps and acting work

Evaluation, mean +- SE.

| quantity | R2 | L2 | R4 | L4 |
|---|---|---|---|---|
| f, evaluation | 0.5191 +- 0.0010 | 0.5070 +- 0.0059 | 0.5156 +- 0.0010 | 0.5022 +- 0.0108 |
| SD of f between seeds | 0.0032 | 0.0187 | 0.0032 | 0.0340 |
| f in training, updates 13 on | 0.5196 | 0.5178 | 0.5178 | 0.5141 |
| decisions per env step (P0 = 1) | 0.7411 | 0.7475 | 0.6145 | 0.6251 |
| acting work per env step (P0 = 1) | 0.8376 +- 0.0006 | 0.8449 +- 0.0033 | 0.7182 +- 0.0009 | 0.7306 +- 0.0094 |
| limit (README 3.4, applies to the mean) | 0.90 | 0.90 | 0.75 | 0.75 |
| over the size limit? | no | no | no | no |

| seed | f, R2 | f, L2 | L2 - R2 | f, R4 | f, L4 | L4 - R4 | work, L2 | work, L4 |
|---|---|---|---|---|---|---|---|---|
| 8100 | 0.5159 | 0.5238 | +0.0079 | 0.5145 | 0.5416 | +0.0271 | 0.8352 | 0.6963 |
| 8101 | 0.5165 | 0.5063 | -0.0102 | 0.5157 | 0.4493 | -0.0664 | 0.8453 | 0.7768 |
| 8102 | 0.5221 | 0.5095 | -0.0126 | 0.5213 | 0.5026 | -0.0188 | 0.8436 | 0.7305 |
| 8103 | 0.5227 | 0.5176 | -0.0051 | 0.5119 | 0.5495 | +0.0375 | 0.8389 | 0.6892 |
| 8104 | 0.5181 | 0.5324 | +0.0144 | 0.5134 | 0.5166 | +0.0032 | 0.8305 | 0.7180 |
| 8105 | 0.5191 | 0.4910 | -0.0281 | 0.5147 | 0.4951 | -0.0196 | 0.8541 | 0.7368 |
| 8106 | 0.5140 | 0.5278 | +0.0138 | 0.5128 | 0.4881 | -0.0248 | 0.8333 | 0.7432 |
| 8107 | 0.5237 | 0.4977 | -0.0260 | 0.5134 | 0.4766 | -0.0368 | 0.8497 | 0.7530 |
| 8108 | 0.5209 | 0.4762 | -0.0447 | 0.5201 | 0.5384 | +0.0183 | 0.8622 | 0.6990 |
| 8109 | 0.5178 | 0.4877 | -0.0301 | 0.5177 | 0.4648 | -0.0530 | 0.8558 | 0.7633 |

* **The f flag works in one direction only.** It shows when L commits less than R, not when L commits more. Here L commits slightly **less** on average (0.0121 and 0.0133). If fewer commits cost fewer points, this favours L. So it does not explain TOO SMALL or OUTSIDE.
* Single seeds differ more, in both directions. In three L4 runs the acting work is above 0.75; the rule looks at the mean.
* Training f is steered by the rule of amendment 2. Evaluation f is not, so it is the independent evidence that the threshold carries over on average.

## Diagnostics (they change no label)

### (a) The same agents, evaluated with every commit rejected

| `reward_pct`, mean (mean -+ 2 SE) | R2 | L2 | R4 | L4 |
|---|---|---|---|---|
| value | 39.16 | 39.57 | 36.34 | 35.36 |
| minus own normal evaluation | -1.24 (-2.79 to +0.31) | +0.71 (+0.34 to +1.08) | +1.28 (+0.50 to +2.05) | +0.40 (+0.02 to +0.78) |
| **minus P0** | **-10.19** (-11.49 to -8.90) | **-9.78** (-11.45 to -8.10) | **-13.01** (-14.12 to -11.90) | **-13.99** (-15.30 to -12.68) |

`score_pct` minus P0: -8.03, -7.53, -8.96, -9.83.

**Even when they look at every step, these agents stay about 10 to 14 points below P0.** This hints that most of the loss lies in what they learned, and little in the blind steps of the evaluation. It is not a clean split: without commits the agents also meet conditions they did not train in.

### (b) Does the check predict harm?

Mean over seeds, +- SE where given.

| | R2 | L2 | R4 | L4 |
|---|---|---|---|---|
| rank correlation of predicted and actual harm | 0.5544 +- 0.0210 | 0.4359 +- 0.0220 | 0.6469 +- 0.0162 | 0.5516 +- 0.0168 |
| predicted harm, mean | 2.0431 | 1.1344 | 4.6022 | 2.5714 |
| actual harm, mean | 2.0449 | 1.1324 | 4.5981 | 2.5669 |

* The reading is R's correlation, because the check did not select R's commits. L's is computed on selected commits and is not compared with R's.
* Actual harm of accepted commits, L - R: -0.9125 +- 0.0525 (k = 2) and -2.0313 +- 0.1241 (k = 4). The two agents have different heads, so this is not due to selection alone.
* **The check works by its own measure, but this brought no reward.** The harm label measures disagreement, not lost points. README section 9 named this limit in advance.

## Cost and failures

| arm | `params_total` / `params_deployed` | GPU-hours per run | GPU-hours, 10 runs | wall time / P0 |
|---|---|---|---|---|
| P0 | 1,254,358 / 879,763 | 0.123 | 1.23 | 1.00 |
| R2 | 1,368,297 / 993,702 | 0.153 | 1.53 | 1.25 |
| L2 | 1,368,297 / 993,702 | 0.151 | 1.51 | 1.23 |
| R4 | 1,383,785 / 1,009,190 | 0.161 | 1.61 | 1.32 |
| L4 | 1,383,785 / 1,009,190 | 0.162 | 1.62 | 1.32 |

* All 50 runs: **7.51 GPU-hours**. The Kaggle quota was charged 3.94 h ([RUNLOG.md](RUNLOG.md)). Each run made 999,424 env steps, all from commit `dccdb583`.
* **Failures: none** of the 50. No seed was added, replaced or dropped.
* The committing agents do less acting work but take longer to run than P0.

## Detectable effects with the measured SDs

Smallest effect found with 80 % power = 2.84 x SD / sqrt(n), the formula of the [proposal](../2026-12-28_phase5_lines/PROPOSAL.md).

| difference | SD `reward_pct` | n = 10 | n = 20 | n = 30 | SD `score_pct` | n = 10 | n = 20 | n = 30 |
|---|---|---|---|---|---|---|---|---|
| L2 - R2 | 1.71 | 1.53 | 1.09 | 0.89 | 1.34 | 1.20 | 0.85 | 0.69 |
| L4 - R4 | 1.43 | 1.28 | 0.91 | 0.74 | 1.05 | 0.94 | 0.66 | 0.54 |
| L2 - P0 | 2.50 | 2.24 | 1.58 | 1.29 | 1.82 | 1.63 | 1.16 | 0.94 |
| L4 - P0 | 1.73 | 1.56 | 1.10 | 0.90 | 1.38 | 1.24 | 0.88 | 0.72 |

With these 10 seeds, HELPS needed a mean L - R above 1.08 (k = 2) or 0.90 (k = 4). The screening was sharp enough for its question.

## What happened before the runs

1. **The first smoke failed** ([SMOKE.md](SMOKE.md)). In this short test run L4's training f was 0.466, outside 0.52 +- 0.05. The 50 runs were blocked.
2. **The cause was measured** ([DIAGNOSIS.md](DIAGNOSIS.md)). The threshold was taken on the same data the check had just been trained on. There its predictions are lower than on fresh data, so the threshold was too low and L committed too rarely. With a threshold from an independent fresh rollout, f was 0.529 (L2) and 0.519 (L4). No code defect was found.
3. **The earlier explanation was wrong.** The first version of this file blamed a threshold that lags behind while the predicted harm still rises. There is no such lag: the threshold and the acting agent use the same parameters.
4. **Amendment 2 corrected the rule:** the threshold level now follows the measured share. Target, limits, seeds and readings stayed. An independent review found no defect ([REVIEW.md](REVIEW.md)).
5. **The second smoke passed** for all five arms ([SMOKE2.md](SMOKE2.md)). It warned that L2's evaluation f was 0.081 below R2's. In the full runs the gap is 0.0121.

## Side effects that matter for the reading

From REVIEW.md section 6 and README sections 5 and 9. They follow from the design and are not defects.

* **R and L learn from fewer decisions than P0:** about 74 % (k = 2) and 61 % (k = 4) of its samples. This may be part of the loss; it was not tested separately.
* **The learning rules work somewhat against L.** It counts more actions per decision and leaves out more decisions at the end of a rollout: 1.42 % against 0.54 % (k = 2), 4.16 % against 1.00 % (k = 4). This can hide a benefit of the check.
* The recipe was tuned for P0 only. This works against R and L alike.
* The check is blind to death: commits cut short by the end of an episode give no label.
* Entropy, KL and clip share are not comparable between the arms and are not interpreted here.
* The agents are told which actions a commit executed. The pre-check agents were not, and their f was different.

## What does not follow

* **"No check can help."** One label, one size, one f, one budget and one learner were tried.
* "The check helps, because it predicts harm." It shows only that disagreement can be predicted.
* "Committing is faster." Less acting work is not speed: the batched code computes the network at every tick.
* "The loss is caused by learning." Diagnostic (a) is a hint.
* Any comparison with a gate, a paper value, block Z or the pre-check runs.

What this means for the proposed lines: [PROPOSAL.md](../2026-12-28_phase5_lines/PROPOSAL.md), section "G5.2 screening (2026-12-30)".

## Departures from README.md

* Amendments 1 to 3, all dated before the 50 runs: the job time limits, the threshold rule with two new record fields, and the second smoke with one added check (`report.py` skips its directory). Seeds, readings, limits and the target f did not change, and nothing was changed after the runs.
* Not registered: the remark marked post hoc under the main result, the per-seed table of f, and the detectable effects with the new SDs. They change no label.

**Sources.** `python3 docs/experiments/2026-12-30_phase5_g52_screening/report.py` prints the readings, the seed tables, both diagnostics and the cost. The per-seed f and acting work come from `results/<arm>__s<seed>.json`. The detectable effects are computed from the unrounded SDs of the same files.
