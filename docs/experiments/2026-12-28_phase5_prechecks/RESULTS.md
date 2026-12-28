# Phase 5 pre-checks C1 and C2: results

TASK-20261228-051, 2026-12-29. Rules: [README.md](README.md), fixed before the runs. All 40 runs finished; n = 10 pairs everywhere. Tables T1-T10 are the output of `python3 docs/experiments/2026-12-28_phase5_prechecks/report.py`.

## Main result

| check | label | mean d (`reward_pct`) | mean -+ 2 SE |
|---|---|---|---|
| **C1**, true success of every action (P1) | **UNRESOLVED** | +0.14 | -1.35 to +1.62 |
| **C2**, k = 2, random acceptance (P2) | **OUTSIDE** the 2.0-point margin | -8.91 | -10.32 to -7.50 |
| **C2**, k = 4, random acceptance (P4) | **OUTSIDE** the 2.0-point margin | -13.48 | -14.90 to -12.06 |

* **C1: no gain was shown, and none was excluded.** Even the simulator's true answer did not clearly help. HELPS is necessary for G5.1 and was not reached. NO HELP was not reached either, because a gain of up to 1.62 fits the data.
* **P1 has a lower `score_pct`: -4.59 +- 1.14 (SE), lower in 9 of 10 seeds.** This decides nothing under the registered rules, but a gate on G5.1 must expect it.
* **C2: committing at random is expensive.** Every seed loses at least 5.91 points (k = 2) and 9.91 points (k = 4). NO ROOM FOR A CHECK does not hold: there is much for a check to win back. The hard part is the margin.
* The SD of d is 2.2 to 2.3, not the 1.72 that PROPOSAL.md assumed. All three arms need more seeds than planned for the same effect.

**These are diagnostics on tuning seeds.** They are not EP-A results, not comparable with papers and not to be pooled with block Z. P1 reads the simulator (oracle control) and never counts for a gate. No line is set here.

## 1. Readings

d = arm minus P0, paired by seed. SD with n - 1, SE = SD / sqrt(10), unrounded values compared.

### T1. Registered readings (reward_pct)

| arm | n | mean d | SD | SE | mean - 2 SE | mean + 2 SE | label |
|---|---|---|---|---|---|---|---|
| P1 | 10 | +0.138 | 2.347 | 0.742 | -1.346 | +1.623 | **UNRESOLVED** |
| P2 | 10 | -8.912 | 2.225 | 0.704 | -10.319 | -7.504 | **OUTSIDE** |
| P4 | 10 | -13.482 | 2.243 | 0.709 | -14.900 | -12.063 | **OUTSIDE** |

* **C1.** HELPS needs mean - 2 SE > 0; it is -1.35. NO HELP needs mean + 2 SE < 1.09; it is +1.62. So UNRESOLVED.
* **Weak-control flag: not set.** For `do`, tanh(g s) is 0.950 to 0.965 in the bin that ends at 507,904 env steps; below 0.5 in 0 of 10 seeds. The agent did use the signal.
* **C2.** OUTSIDE needs mean + 2 SE < -2.0; it is -7.50 (k = 2) and -12.06 (k = 4).
* No reading is missing.

### T2. reward_pct per seed

| seed | P0 | P1 | P2 | P4 | P1 - P0 | P2 - P0 | P4 - P0 |
|---|---|---|---|---|---|---|---|
| 8000 | 47.71 | 48.51 | 40.23 | 37.57 | +0.80 | -7.48 | -10.14 |
| 8001 | 48.79 | 50.05 | 38.44 | 34.23 | +1.26 | -10.35 | -14.56 |
| 8002 | 50.92 | 52.24 | 39.83 | 36.20 | +1.31 | -11.10 | -14.72 |
| 8003 | 49.06 | 48.53 | 39.29 | 33.36 | -0.53 | -9.77 | -15.70 |
| 8004 | 52.41 | 47.46 | 39.35 | 36.47 | -4.95 | -13.07 | -15.94 |
| 8005 | 47.83 | 49.59 | 40.86 | 36.54 | +1.76 | -6.98 | -11.29 |
| 8006 | 50.30 | 49.91 | 41.16 | 37.04 | -0.39 | -9.14 | -13.26 |
| 8007 | 47.14 | 51.05 | 41.23 | 37.23 | +3.91 | -5.91 | -9.91 |
| 8008 | 49.02 | 47.46 | 40.43 | 34.16 | -1.56 | -8.59 | -14.86 |
| 8009 | 48.97 | 48.76 | 42.24 | 34.53 | -0.21 | -6.73 | -14.44 |
| **mean** | 49.22 | 49.36 | 40.31 | 35.74 | +0.14 | -8.91 | -13.48 |
| **SD** | 1.60 | 1.53 | 1.12 | 1.51 | 2.35 | 2.23 | 2.24 |
| **SE** | 0.51 | 0.48 | 0.35 | 0.48 | 0.74 | 0.70 | 0.71 |

### T3. score_pct per seed

| seed | P0 | P1 | P2 | P4 | P1 - P0 | P2 - P0 | P4 - P0 |
|---|---|---|---|---|---|---|---|
| 8000 | 20.83 | 12.39 | 13.31 | 12.90 | -8.44 | -7.52 | -7.92 |
| 8001 | 17.69 | 17.04 | 12.51 | 10.56 | -0.65 | -5.18 | -7.13 |
| 8002 | 20.88 | 18.95 | 14.30 | 11.82 | -1.93 | -6.59 | -9.06 |
| 8003 | 19.85 | 12.93 | 12.93 | 10.23 | -6.92 | -6.92 | -9.62 |
| 8004 | 22.25 | 14.70 | 14.13 | 12.26 | -7.55 | -8.12 | -10.00 |
| 8005 | 16.08 | 16.01 | 13.90 | 12.22 | -0.07 | -2.17 | -3.86 |
| 8006 | 20.47 | 15.85 | 14.28 | 12.45 | -4.62 | -6.20 | -8.02 |
| 8007 | 19.13 | 19.34 | 13.99 | 11.81 | +0.22 | -5.13 | -7.32 |
| 8008 | 20.89 | 12.72 | 12.94 | 10.70 | -8.17 | -7.95 | -10.19 |
| 8009 | 20.76 | 13.01 | 14.87 | 10.61 | -7.75 | -5.89 | -10.15 |
| **mean** | 19.88 | 15.29 | 13.72 | 11.56 | -4.59 | -6.17 | -8.33 |
| **SD** | 1.81 | 2.58 | 0.75 | 0.95 | 3.62 | 1.75 | 1.96 |
| **SE** | 0.57 | 0.82 | 0.24 | 0.30 | 1.14 | 0.55 | 0.62 |

### T4. d and the detectable effect, 2.84 x SD / sqrt(n)

| arm | metric | mean d | SD | SE | mean -+ 2 SE | n = 10 | n = 20 | n = 30 |
|---|---|---|---|---|---|---|---|---|
| P1 | reward_pct | +0.14 | 2.35 | 0.74 | -1.35 to +1.62 | 2.11 | 1.49 | 1.22 |
| P1 | score_pct | -4.59 | 3.62 | 1.14 | -6.88 to -2.30 | 3.25 | 2.30 | 1.88 |
| P2 | reward_pct | -8.91 | 2.23 | 0.70 | -10.32 to -7.50 | 2.00 | 1.41 | 1.15 |
| P2 | score_pct | -6.17 | 1.75 | 0.55 | -7.27 to -5.06 | 1.57 | 1.11 | 0.91 |
| P4 | reward_pct | -13.48 | 2.24 | 0.71 | -14.90 to -12.06 | 2.01 | 1.42 | 1.16 |
| P4 | score_pct | -8.33 | 1.96 | 0.62 | -9.56 to -7.09 | 1.76 | 1.24 | 1.01 |

* Seed-to-seed noise is large: an earlier rerun of the same recipe and seed changed `reward_pct` by up to 2.34 points. The value of C1 is far inside that, the losses of C2 far outside.
* All three comparisons share P0, so its luck moves all of them. No correction was made for several labels.

## 2. Commits: share, decisions, multiply-adds

### T5. Commit statistics

| arm | quantity | mean | SD | SE | range | detectable at n = 20 |
|---|---|---|---|---|---|---|
| P2 | f, evaluation | 0.4981 | 0.0028 | 0.0009 | 0.4921 to 0.5025 | 0.0018 |
| P2 | f, training | 0.4992 | 0.0005 | 0.0002 | 0.4986 to 0.5002 | 0.0003 |
| P2 | decisions per env step (P0 = 1) | 0.7515 | 0.0014 | 0.0004 | 0.7494 to 0.7545 | 0.0009 |
| P2 | multiply-adds per env step / P0 | 0.8118 | 0.0015 | 0.0005 | 0.8095 to 0.8151 | 0.0010 |
| P2 | training decisions left out | 0.0052 | 0.0001 | 0.0000 | 0.0050 to 0.0053 | 0.0000 |
| P4 | f, evaluation | 0.4963 | 0.0044 | 0.0014 | 0.4907 to 0.5051 | 0.0028 |
| P4 | f, training | 0.4976 | 0.0009 | 0.0003 | 0.4964 to 0.4989 | 0.0006 |
| P4 | decisions per env step (P0 = 1) | 0.6289 | 0.0033 | 0.0010 | 0.6223 to 0.6331 | 0.0021 |
| P4 | multiply-adds per env step / P0 | 0.6957 | 0.0037 | 0.0012 | 0.6884 to 0.7004 | 0.0023 |
| P4 | training decisions left out | 0.0094 | 0.0001 | 0.0000 | 0.0092 to 0.0095 | 0.0001 |

* f, decisions and multiply-adds agree with the registered expectation (0.5; 0.75 and 0.625; 0.810 and 0.691).
* P0 decides at every step, so its values are 1.
* Multiply-adds count matrix products of the acting network. They do not mean "faster": the batched code computes the network at every tick, and P2 and P4 took longer to train than P0 (T7).

## 3. P1: learned scales

### T6. P1: final scales s, adjustment 3 x tanh(4 s), share of successful branches in training

| action | s, mean | s, range | adjustment, mean | adjustment, range | success, % |
|---|---|---|---|---|---|
| do | +0.609 | +0.589 to +0.627 | +2.95 | +2.95 to +2.96 | 18.37 |
| place_stone | +0.277 | +0.217 to +0.343 | +2.40 | +2.10 to +2.64 | 5.39 |
| place_table | +0.403 | +0.378 to +0.427 | +2.77 | +2.72 to +2.81 | 11.49 |
| place_furnace | +0.292 | +0.238 to +0.346 | +2.45 | +2.22 to +2.64 | 5.29 |
| place_plant | +0.321 | +0.297 to +0.353 | +2.57 | +2.49 to +2.66 | 28.02 |
| make_wood_pickaxe | +0.455 | +0.400 to +0.496 | +2.84 | +2.76 to +2.89 | 4.15 |
| make_stone_pickaxe | +0.098 | +0.080 to +0.157 | +1.11 | +0.92 to +1.67 | 1.65 |
| make_iron_pickaxe | +0.090 | +0.060 to +0.122 | +1.03 | +0.71 to +1.36 | 1.56 |
| make_wood_sword | +0.408 | +0.377 to +0.448 | +2.78 | +2.72 to +2.84 | 4.15 |
| make_stone_sword | +0.111 | +0.069 to +0.154 | +1.24 | +0.81 to +1.65 | 1.65 |
| make_iron_sword | +0.072 | +0.051 to +0.084 | +0.84 | +0.61 to +0.97 | 1.56 |
| noop (not adjusted) | 0 | 0 | 0 | 0 | 1.56 |

Final scale s per seed:

| seed | do | place_stone | place_table | place_furnace | place_plant | make_wood_pickaxe | make_stone_pickaxe | make_iron_pickaxe | make_wood_sword | make_stone_sword | make_iron_sword |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8000 | +0.611 | +0.256 | +0.401 | +0.334 | +0.343 | +0.463 | +0.086 | +0.115 | +0.430 | +0.069 | +0.073 |
| 8001 | +0.602 | +0.274 | +0.408 | +0.256 | +0.353 | +0.464 | +0.080 | +0.106 | +0.448 | +0.094 | +0.079 |
| 8002 | +0.614 | +0.268 | +0.427 | +0.238 | +0.324 | +0.467 | +0.157 | +0.103 | +0.410 | +0.135 | +0.051 |
| 8003 | +0.608 | +0.343 | +0.418 | +0.346 | +0.334 | +0.496 | +0.097 | +0.070 | +0.414 | +0.092 | +0.079 |
| 8004 | +0.627 | +0.217 | +0.378 | +0.318 | +0.307 | +0.454 | +0.088 | +0.092 | +0.428 | +0.081 | +0.079 |
| 8005 | +0.604 | +0.260 | +0.393 | +0.245 | +0.309 | +0.421 | +0.100 | +0.093 | +0.378 | +0.153 | +0.084 |
| 8006 | +0.589 | +0.290 | +0.385 | +0.296 | +0.297 | +0.400 | +0.084 | +0.074 | +0.408 | +0.138 | +0.079 |
| 8007 | +0.611 | +0.257 | +0.422 | +0.261 | +0.326 | +0.437 | +0.116 | +0.069 | +0.377 | +0.154 | +0.071 |
| 8008 | +0.604 | +0.306 | +0.406 | +0.339 | +0.305 | +0.485 | +0.085 | +0.122 | +0.381 | +0.094 | +0.057 |
| 8009 | +0.621 | +0.298 | +0.387 | +0.284 | +0.316 | +0.463 | +0.086 | +0.060 | +0.408 | +0.100 | +0.072 |

* The scale of `do` ends at almost the full adjustment of 3 in every seed. The stone and iron tools reach only about 1. The no-op row shows how often the label is true by nature (1.56 %).
* `branch_match` is 1.0 in all 10 runs, so the branches equal the real steps.

## 4. Size, time, failures

### T7. Size and time

| arm | params_total | params_deployed | GPU-h per run | range | GPU-h, all runs | train_seconds | env steps per s | wall / P0 |
|---|---|---|---|---|---|---|---|---|
| P0 | 1,254,358 | 879,763 | 0.117 | 0.115 to 0.119 | 1.17 | 340 | 2,943 | 1.00 |
| P1 | 1,254,375 | 879,780 | 0.139 | 0.135 to 0.143 | 1.39 | 395 | 2,528 | 1.19 |
| P2 | 1,324,519 | 949,924 | 0.135 | 0.132 to 0.138 | 1.35 | 398 | 2,514 | 1.16 |
| P4 | 1,329,127 | 954,532 | 0.145 | 0.142 to 0.153 | 1.45 | 439 | 2,275 | 1.24 |

* GPU-hours = `wall_seconds` / 3600. **All 40 runs: 5.36 GPU-hours.** Session time: 5,174 s + 5,167 s = **2.87 hours** of 2 x T4 ([RUNLOG.md](RUNLOG.md)); 2.88 hours of quota.
* Env steps: 999,424 per run. P1 also used 16,990,208 branched training steps per run, counted as auxiliary.
* **Failures: none.** No run crashed, was skipped or was repeated. No seed was added, replaced or dropped.

### T8. Training diagnostics (last of 10 bins, then mean of the bins) and evaluation episodes

| arm | entropy, last | KL, last | clip share, last | entropy | KL | clip share | episode length | censored |
|---|---|---|---|---|---|---|---|---|
| P0 | 0.8513 | 0.0051 | 0.0545 | 1.4153 | 0.0400 | 0.2783 | 246.3 | 0 |
| P1 | 0.9414 | 0.0046 | 0.0518 | 1.4506 | 0.0349 | 0.2667 | 264.9 | 0 |
| P2 | 1.4966 | 0.0051 | 0.0567 | 2.2586 | 0.0430 | 0.3067 | 194.0 | 0 |
| P4 | 2.3247 | 0.0053 | 0.0596 | 2.9915 | 0.0486 | 0.3140 | 179.3 | 0 |

* Entropy, KL and clip share of P2 and P4 are joint values over the executed actions. **Do not compare them with P0's.** Those of P1 belong to the adjusted scores.

## 5. Post hoc: where the differences sit

Not registered. It explains nothing with certainty and changes no label.

### T9. POST HOC, not registered: achievement rates, %, mean over seeds

| achievement | P0 | P1 | P2 | P4 | P1 - P0 | P2 - P0 | P4 - P0 |
|---|---|---|---|---|---|---|---|
| collect_wood | 99.80 | 99.88 | 99.61 | 99.45 | +0.08 | -0.20 | -0.35 |
| place_table | 98.32 | 99.34 | 98.01 | 96.17 | +1.02 | -0.31 | -2.15 |
| eat_cow | 80.31 | 80.98 | 40.27 | 21.52 | +0.66 | -40.04 | -58.79 |
| collect_sapling | 93.83 | 98.16 | 90.86 | 88.55 | +4.34 | -2.97 | -5.27 |
| collect_drink | 67.46 | 75.51 | 56.05 | 48.20 | +8.05 | -11.41 | -19.26 |
| make_wood_pickaxe | 87.11 | 89.14 | 77.34 | 68.05 | +2.03 | -9.77 | -19.06 |
| make_wood_sword | 78.91 | 85.90 | 71.88 | 61.17 | +6.99 | -7.03 | -17.73 |
| place_plant | 92.97 | 90.74 | 86.84 | 84.80 | -2.23 | -6.13 | -8.16 |
| defeat_zombie | 23.09 | 0.27 | 14.53 | 9.10 | -22.81 | -8.55 | -13.98 |
| collect_stone | 78.87 | 84.41 | 58.28 | 42.54 | +5.55 | -20.59 | -36.33 |
| place_stone | 68.55 | 80.59 | 47.11 | 31.41 | +12.03 | -21.45 | -37.15 |
| eat_plant | 0.00 | 0.04 | 0.00 | 0.00 | +0.04 | +0.00 | +0.00 |
| defeat_skeleton | 1.60 | 0.55 | 1.95 | 1.21 | -1.05 | +0.35 | -0.39 |
| make_stone_pickaxe | 21.29 | 8.40 | 2.07 | 1.88 | -12.89 | -19.22 | -19.41 |
| make_stone_sword | 30.66 | 10.16 | 2.70 | 1.76 | -20.51 | -27.97 | -28.91 |
| wake_up | 61.84 | 71.84 | 79.61 | 89.41 | +10.00 | +17.77 | +27.58 |
| place_furnace | 69.49 | 79.30 | 48.59 | 33.98 | +9.80 | -20.90 | -35.51 |
| collect_coal | 27.15 | 29.80 | 10.86 | 6.91 | +2.66 | -16.29 | -20.23 |
| collect_iron | 1.52 | 0.82 | 0.16 | 0.04 | -0.70 | -1.37 | -1.48 |
| collect_diamond | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 | +0.00 | +0.00 |
| make_iron_pickaxe | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 | +0.00 | +0.00 |
| make_iron_sword | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 | +0.00 | +0.00 |

* **P1 almost stops killing zombies: 0.27 % against 23.09 %.** The likely cause is the label. It calls every hit on a zombie a failure, also the killing one (README.md 4.2, a known weak spot), so the learned adjustment pushes `do` down there. This rate alone costs P1 1.04 points of `reward_pct`.
* P1 also makes fewer stone pickaxes and stone swords (-12.89 and -20.51 percentage points). The cause was not examined. Most basic items rise.
* P2 and P4 lose most on cows, stone, the furnace and stone tools. They gain only on `wake_up` and, for P2, a little on `defeat_skeleton`.
* So C1 tested a **success signal with a flawed label**, not success information in general.

## 6. Values PROPOSAL.md called missing

| value | now |
|---|---|
| SD of d with the new part | **measured for stand-ins only:** 2.35 `reward_pct` / 3.62 `score_pct` (true success); 2.23 / 1.75 (k = 2) and 2.24 / 1.96 (k = 4), random acceptance. A learned predictor or check may differ |
| loss from committing | **measured** for random acceptance at f = 0.5: 8.91 (k = 2), 13.48 (k = 4) |
| spread of f and of decision work | **measured** for random acceptance (T5): SD of f 0.0028 and 0.0044; SD of work 0.0015 and 0.0037 |
| cost per run of a commit agent | **measured without a check:** 0.135 (k = 2) and 0.145 (k = 4) GPU-hours, 1.16 and 1.24 times P0 |
| cost of an agent with X1 | still missing |
| accuracy of X1 for the generic success label | still missing |
| what the check of G5.2 predicts | still not specified |

## 7. Side effects that belong to the reading

From [REVIEW.md](REVIEW.md), section 5, and README.md, section 8.

**P1**
* The bits also shift moves, sleep and no-op relative to the other actions. When nothing works, "walk on" becomes up to 20 times more likely against them.
* The bits contain the luck of the coming step, for example whether this try at a sapling works. No predictor can know that.
* The recipe was tuned for P0 only. The same holds for P2 and P4.
* README.md promised the use of `do` next to its success rate. The result files do not store it: **missing**.

**P2 and P4: the loss is that of the whole agent, not of open-loop acting alone.** It also contains:
* fewer decisions to learn from, about 75 % and 62.5 % of P0's, in every loss;
* lambda and the GRU running on decisions instead of env steps;
* a new head, trained from the executed actions only;
* an agent that is not told which actions were executed. PROPOSAL.md would tell it, and may lose less.

How much each contributes was not measured.

## 8. What does not follow

* "Preconditions do not help", or "they do". C1 is unresolved, and it covers one label, one way of using it and one budget.
* "A learned predictor would do as well as P1", or "G5.1 would fail". P1 is an upper bound only for this way of using success.
* "No check can reach the margin", or "a check will win". No check was tested.
* A loss at another share. Random acceptance at f = 0.5 says nothing about another f, nor about a check that picks good moments.
* "k = 2 is better than k = 4" as a design choice. k = 2 loses less but also saves less, and that comparison was not registered.
* Any comparison with a gate, a paper value or block Z.

## 9. What it means for the proposed lines

Discussed in [PROPOSAL.md](../2026-12-28_phase5_lines/PROPOSAL.md), section "Pre-check results (2026-12-29)". The figures come from here:

### T10. Lines of PROPOSAL.md with the measured SD of d: needed for 80 % power

| line | seeds | SD from | needs |
|---|---|---|---|
| A1 | 20 | P1 | true gain of 1.49 for each condition |
| A2 | 10 | P1 | true gain of 2.11 reward_pct and 3.25 score_pct |
| A3 | 20 | P1 | true d of +0.49 against the control at full steps; gain of 1.49 at equal steps |
| B1 | 20 | P4 | true d of -0.58 or more |
| B2 | 30 | P2 | true d of +0.15 or more |
| B3 | 20 | P4 | as B1; and 1.42 better than random acceptance (SD of that difference assumed equal) |

* Seeds per arm for a detectable effect of 1.09 with the SD of P1: **38**.
* Work left for a check: 75,373 multiply-adds per decision for k = 4 under the limit 0.75; 102,458 for k = 2 under the limit 0.90.
* GPU-hours without the cost of a check: B1 5.2, B2 7.6, B3 8.2. Twenty new pairs of P0 and P1: 5.1.

## Departures from README.md

* The analysis is `report.py`, not `analyse.py`. The result files are in `results/`, not `results/C/`.
* T9 and its reading are post hoc. Everything else was registered or asked for in the task.
