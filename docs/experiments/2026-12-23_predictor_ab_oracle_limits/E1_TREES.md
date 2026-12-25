# E1: tree arms X0 and X1 (TASK-20261223-046, t4)

XGBoost predictors, trained prequentially on the E1 transition logs of seeds 7400 and 7401 and scored with the shared scorer
(`src/pipeline/predictor_scoring.py`, unchanged). Pre-registration: [README.md](README.md) (E1 and the amendment on the tree settings), events and
baselines: [EVENTS.md](EVENTS.md). Diagnostics, no gate. **X1 is "P5: admissible (owner ruling 2026-12-26)".**

## Result

| mean of seeds 7400, 7401 (line) | X0 | X1 [P5: admissible (owner ruling 2026-12-26)] |
|---|---|---|
| success accuracy (>= 0.95) | 0.9907 | 0.9920 |
| reward MSE ratio (<= 0.30) | **0.3786** | 0.1699 |
| inventory + intrinsics exact (>= 0.80) | 0.8905 | 0.8930 |
| success recall (validity, >= 0.95) | 0.9869 | 0.9884 |
| **sufficient** | **no** (reward line, both seeds: 0.381, 0.376) | **yes** (both seeds: 0.165, 0.175) |

* **X0 is not sufficient, X1 is.** Under the fixed reading, "only X1 sufficient" means trees need the owner's P5 ruling on the relational features
  (given 2026-12-26: admissible).
  Whether that row applies also depends on W0-W2, which are not part of this file.
* **The difference is the reward alone.** The other three numbers of X0 and X1 differ by at most 0.003. On reward events X0 predicts 0.60 of
  reward on average, X1 0.82. X0 has no episode memory and an achievement pays once per episode (foreseen in the README). X1 adds relational features
  and memory together, so this run does not say which of the two helps.
* **The pooled line hides the rare events.** Success recall on the headline range: stone pickaxe 15 % (X0) / 35 % (X1), stone sword 26 % / 30 %,
  collecting iron 2 % / 13 % (means of the seeds; 341 / 618, 276 / 47 and 17 / 24 successes). Iron tools and diamond never succeed in the logs, so
  nothing is known about them. Caveat (i) of the README applies: passing does not show that the tree arms can imagine the next technology step.
* **X1 is not better at crafting everywhere:** wood pickaxe and wood sword are 100.00 % with X0 and about 99 % with X1. A likely reason, not tested:
  its count of tables in view stands in for the adjacency that decides, which no X1 feature states.
* **0.998 is not reached** by either arm.

## Settings

* XGBoost: `xgboost-cpu` 3.5.0 (added to the PC venv; `probe` after the install: jax 0.12.1, flax 0.12.12, optax 0.2.9, craftax 1.7.0, numpy 2.5.5,
  unchanged). `hist`, depth 8, eta 0.2, 200 rounds, `max_bin` 256, seed 0. The example values of the task; no setting was compared, nothing was tuned.
* Reward: one squared-error regressor. Inventory and intrinsics: classifier of the change per slot, most likely class. Front cell: multi-class.
  Episode-ending steps have weight 0 in all targets but the reward. A slot with one class in the training rows is a constant.
* X0: 1362 columns (observation as integers, light level as round(255 x), one-hot action). X1: 1453 columns, adding the front cell (21), counts of
  the view (21) and 49 latches ("count k has increased / decreased", "action a was followed by an inventory change"), from earlier transitions of the
  same episode only. **Deviation from model v3:** its memory is a learned network, which trees cannot train; these latches are the fixed analogue
  registered in the README. No achievement name, recipe or requirement is used, and the achievement bits are not read.
* Cadence as registered: 10 refits from scratch. A model fitted on the rollouts [0, r) scores [r, next point); rollouts 0-11 are never scored.
* Lane: PC CPU, one job per seed, **3 threads instead of 4** (the PC was set to `half`, 8 threads for all jobs, so 2 stayed free). Code `1fcf1f9`.
* Logs: manifest sha256 `9d69b0c4...` (7400) and `8cd958f1...` (7401), checked against the policy records, all arrays verified.
* `reward_pct` / `score_pct` in the result files are the logging policy's, not a predictor's.
* Checks: `tests.test_predictor_trees` on the PC, 7 tests OK; `result_schema.validate` of the four result files: nothing missing.

## The exact match is above the "one observation" ceiling

X0 reaches 0.889 / 0.892, above the 86.94 / 86.62 % that EVENTS.md gives as ceiling from one observation. That ceiling assumes that no intrinsics change
outside the action's visible effect can be predicted. It leaves out the **light level**, which is part of the observation and follows the time of day:
it is the largest feature of the food and drink models and among the two largest of the energy models (last refit, both arms and seeds), so it
probably serves as a clock for the hidden counters. No ablation was run. X0 is fed only the present observation and the action, and the test shows that no feature of step t changes when later steps change.
So the figure in EVENTS.md is not an upper bound. The registered line (0.80) is unaffected.

## Not done

* No per-step predictions are stored, so errors cannot be broken down further without a rerun (about 3.5 h per seed).
* No MLflow ingest and no `MODEL_REGISTRY.yaml` entry (the arm names are registered by another task).

## Headline by seed (last 30 %, rollouts 172-244, 299,008 transitions)

X1 is **P5: admissible (owner ruling 2026-12-26)** in every column and table.

| metric (line) | X0 7400 | X0 7401 | X0 mean | X1 7400 | X1 7401 | X1 mean |
|---|---|---|---|---|---|---|
| success accuracy, pooled (>= 0.95) | 0.9920 | 0.9893 | 0.9907 | 0.9918 | 0.9923 | 0.9920 |
| reward MSE ratio (<= 0.30) | 0.3814 | 0.3758 | 0.3786 | 0.1652 | 0.1746 | 0.1699 |
| inventory + intrinsics exact (>= 0.80) | 0.8890 | 0.8919 | 0.8905 | 0.8914 | 0.8946 | 0.8930 |
| success recall (validity, >= 0.95) | 0.9889 | 0.9850 | 0.9869 | 0.9879 | 0.9889 | 0.9884 |
| failure recall | 0.9963 | 0.9963 | 0.9963 | 0.9972 | 0.9978 | 0.9975 |
| success precision | 0.9973 | 0.9977 | 0.9975 | 0.9979 | 0.9986 | 0.9983 |
| balanced accuracy | 0.9926 | 0.9906 | 0.9916 | 0.9926 | 0.9933 | 0.9929 |
| inventory exact | 0.9906 | 0.9918 | 0.9912 | 0.9905 | 0.9924 | 0.9914 |
| intrinsics exact | 0.8977 | 0.8996 | 0.8986 | 0.9002 | 0.9019 | 0.9011 |
| front cell accuracy | 0.9988 | 0.9989 | 0.9988 | 0.9994 | 0.9994 | 0.9994 |
| front cell, changed cells | 0.9990 | 0.9990 | 0.9990 | 0.9993 | 0.9992 | 0.9992 |
| mean predicted reward on reward events | 0.5969 | 0.6022 | 0.5995 | 0.8247 | 0.8148 | 0.8198 |
| accuracy, types that vary | 0.9892 | 0.9850 | 0.9871 | 0.9889 | 0.9892 | 0.9890 |
| success recall, types that vary | 0.9811 | 0.9728 | 0.9770 | 0.9794 | 0.9799 | 0.9796 |

## Flags and decision (mean of the two seeds, unrounded)

|  | X0 | X1 [P5: admissible (owner ruling 2026-12-26)] |
|---|---|---|
| owner's line met | **no** | yes |
| validity condition met | yes | yes |
| **sufficient** | **no** | yes |
| accuracy 0.998 reached (information) | **no** | **no** |

## Baselines from EVENTS.md (same rows, last 30 %)

| baseline | 7400 | 7401 |
|---|---|---|
| always fails: accuracy (%) | 41.73 | 38.30 |
| pooled majority: accuracy (%) | 58.27 | 61.70 |
| majority of each type: accuracy (%) | 76.56 | 78.82 |
| nothing changes: success recall (%) | 0.00 | 0.00 |
| nothing changes: inventory + intrinsics exact (%) | 74.80 | 73.78 |
| nothing changes: inventory exact (%) | 86.20 | 85.33 |
| nothing changes: intrinsics exact (%) | 86.90 | 86.51 |
| nothing changes: front cell (%) | 63.17 | 61.15 |
| predict 0: reward MSE ratio (%) | 100 | 100 |
| EVENTS.md exact ceiling from one observation (see below) (%) | 86.94 | 86.62 |

## Per event type, X0

n and successes are the attempts and true successes of the headline range; the rest in %, seed 7400 / 7401 / mean. '-' = undefined (no success or no failure).

| type | n 7400 / 7401 | successes 7400 / 7401 | accuracy | success recall | failure recall |
|---|---|---|---|---|---|
| make_wood_pickaxe | 7056 / 4525 | 2545 / 2508 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 |
| make_stone_pickaxe | 4639 / 6815 | 341 / 618 | 94.33 / 91.55 / 92.94 | 22.87 / 6.80 / 14.84 | 100.00 / 100.00 / 100.00 |
| make_iron_pickaxe | 903 / 188 | 0 / 0 | 100.00 / 100.00 / 100.00 | - / - / - | 100.00 / 100.00 / 100.00 |
| make_wood_sword | 4085 / 3442 | 1916 / 2011 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 |
| make_stone_sword | 4045 / 1776 | 276 / 47 | 96.19 / 97.58 / 96.89 | 44.20 / 8.51 / 26.36 | 100.00 / 100.00 / 100.00 |
| make_iron_sword | 456 / 556 | 0 / 0 | 100.00 / 100.00 / 100.00 | - / - / - | 100.00 / 100.00 / 100.00 |
| place_stone | 6962 / 7502 | 3247 / 3211 | 99.58 / 99.24 / 99.41 | 99.97 / 100.00 / 99.98 | 99.25 / 98.67 / 98.96 |
| place_table | 4939 / 5316 | 3748 / 4398 | 99.78 / 99.81 / 99.79 | 100.00 / 99.98 / 99.99 | 99.08 / 99.02 / 99.05 |
| place_furnace | 4264 / 5972 | 1839 / 2165 | 99.25 / 99.46 / 99.36 | 99.95 / 100.00 / 99.97 | 98.72 / 99.16 / 98.94 |
| place_plant | 4358 / 4435 | 2009 / 1591 | 99.98 / 99.93 / 99.95 | 100.00 / 100.00 / 100.00 | 99.96 / 99.89 / 99.93 |
| collect_wood | 14745 / 17633 | 14745 / 17633 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | - / - / - |
| collect_stone | 10848 / 10347 | 7961 / 7519 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 |
| collect_coal | 864 / 674 | 377 / 330 | 92.94 / 96.74 / 94.84 | 94.16 / 93.33 / 93.75 | 91.99 / 100.00 / 96.00 |
| collect_iron | 403 / 306 | 17 / 24 | 95.78 / 92.48 / 94.13 | 0.00 / 4.17 / 2.08 | 100.00 / 100.00 / 100.00 |
| collect_diamond | 81 / 18 | 0 / 0 | 100.00 / 100.00 / 100.00 | - / - / - | 100.00 / 100.00 / 100.00 |
| drink_water | 2353 / 2161 | 2353 / 2161 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | - / - / - |
| eat_ripe_plant | 0 / 0 | 0 / 0 | - / - / - | - / - / - | - / - / - |
| pooled | 71001 / 71666 | 41374 / 44216 | 99.20 / 98.93 / 99.07 | 98.89 / 98.50 / 98.69 | 99.63 / 99.63 / 99.63 |
| pooled_types_that_vary | 52463 / 51110 | 24276 / 24422 | 98.92 / 98.50 / 98.71 | 98.11 / 97.28 / 97.70 | 99.61 / 99.62 / 99.62 |

## Per event type, X1 [P5: admissible (owner ruling 2026-12-26)]

n and successes are the attempts and true successes of the headline range; the rest in %, seed 7400 / 7401 / mean. '-' = undefined (no success or no failure).

| type | n 7400 / 7401 | successes 7400 / 7401 | accuracy | success recall | failure recall |
|---|---|---|---|---|---|
| make_wood_pickaxe | 7056 / 4525 | 2545 / 2508 | 99.42 / 99.12 / 99.27 | 98.55 / 98.84 / 98.69 | 99.91 / 99.45 / 99.68 |
| make_stone_pickaxe | 4639 / 6815 | 341 / 618 | 94.65 / 94.42 / 94.54 | 27.86 / 42.88 / 35.37 | 99.95 / 99.56 / 99.76 |
| make_iron_pickaxe | 903 / 188 | 0 / 0 | 100.00 / 100.00 / 100.00 | - / - / - | 100.00 / 100.00 / 100.00 |
| make_wood_sword | 4085 / 3442 | 1916 / 2011 | 99.24 / 98.69 / 98.97 | 98.59 / 97.96 / 98.28 | 99.82 / 99.72 / 99.77 |
| make_stone_sword | 4045 / 1776 | 276 / 47 | 95.92 / 97.75 / 96.83 | 41.67 / 19.15 / 30.41 | 99.89 / 99.88 / 99.89 |
| make_iron_sword | 456 / 556 | 0 / 0 | 100.00 / 100.00 / 100.00 | - / - / - | 100.00 / 100.00 / 100.00 |
| place_stone | 6962 / 7502 | 3247 / 3211 | 99.94 / 99.93 / 99.94 | 100.00 / 100.00 / 100.00 | 99.89 / 99.88 / 99.89 |
| place_table | 4939 / 5316 | 3748 / 4398 | 99.88 / 99.96 / 99.92 | 99.97 / 99.98 / 99.98 | 99.58 / 99.89 / 99.74 |
| place_furnace | 4264 / 5972 | 1839 / 2165 | 99.55 / 99.85 / 99.70 | 100.00 / 100.00 / 100.00 | 99.22 / 99.76 / 99.49 |
| place_plant | 4358 / 4435 | 2009 / 1591 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 |
| collect_wood | 14745 / 17633 | 14745 / 17633 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | - / - / - |
| collect_stone | 10848 / 10347 | 7961 / 7519 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 |
| collect_coal | 864 / 674 | 377 / 330 | 93.87 / 98.07 / 95.97 | 97.08 / 96.67 / 96.87 | 91.38 / 99.42 / 95.40 |
| collect_iron | 403 / 306 | 17 / 24 | 96.03 / 93.79 / 94.91 | 5.88 / 20.83 / 13.36 | 100.00 / 100.00 / 100.00 |
| collect_diamond | 81 / 18 | 0 / 0 | 100.00 / 100.00 / 100.00 | - / - / - | 100.00 / 100.00 / 100.00 |
| drink_water | 2353 / 2161 | 2353 / 2161 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | - / - / - |
| eat_ripe_plant | 0 / 0 | 0 / 0 | - / - / - | - / - / - | - / - / - |
| pooled | 71001 / 71666 | 41374 / 44216 | 99.18 / 99.23 / 99.20 | 98.79 / 98.89 / 98.84 | 99.72 / 99.78 / 99.75 |
| pooled_types_that_vary | 52463 / 51110 | 24276 / 24422 | 98.89 / 98.92 / 98.90 | 97.94 / 97.99 / 97.96 | 99.70 / 99.77 / 99.74 |

## Learning curve

Each point = the 10 rollouts after a refit (40,960 transitions). Values: seed 7400 / 7401 / mean.


**success accuracy**

| transitions | X0 | X1 [P5: admissible (owner ruling 2026-12-26)] |
|---|---|---|
| 49,152 | 0.9884 / 0.9910 / 0.9897 | 0.9939 / 0.9954 / 0.9946 |
| 98,304 | 0.9886 / 0.9900 / 0.9893 | 0.9924 / 0.9939 / 0.9932 |
| 200,704 | 0.9913 / 0.9984 / 0.9948 | 0.9902 / 0.9901 / 0.9901 |
| 401,408 | 0.9942 / 0.9777 / 0.9859 | 0.9960 / 0.9891 / 0.9926 |
| 700,416 | 0.9971 / 0.9960 / 0.9965 | 0.9972 / 0.9965 / 0.9969 |

**success recall**

| transitions | X0 | X1 [P5: admissible (owner ruling 2026-12-26)] |
|---|---|---|
| 49,152 | 0.9304 / 0.9535 / 0.9419 | 0.9508 / 0.9649 / 0.9579 |
| 98,304 | 0.9379 / 0.9534 / 0.9456 | 0.9537 / 0.9722 / 0.9630 |
| 200,704 | 0.9747 / 0.9961 / 0.9854 | 0.9747 / 0.9767 / 0.9757 |
| 401,408 | 0.9908 / 0.9764 / 0.9836 | 0.9933 / 0.9864 / 0.9898 |
| 700,416 | 0.9974 / 0.9960 / 0.9967 | 0.9965 / 0.9947 / 0.9956 |

**reward MSE ratio**

| transitions | X0 | X1 [P5: admissible (owner ruling 2026-12-26)] |
|---|---|---|
| 49,152 | 0.6893 / 0.6572 / 0.6733 | 0.5447 / 0.4841 / 0.5144 |
| 98,304 | 0.5023 / 0.5800 / 0.5411 | 0.3443 / 0.3624 / 0.3533 |
| 200,704 | 0.4847 / 0.4016 / 0.4432 | 0.2770 / 0.2838 / 0.2804 |
| 401,408 | 0.3803 / 0.4101 / 0.3952 | 0.1818 / 0.2324 / 0.2071 |
| 700,416 | 0.3828 / 0.4071 / 0.3950 | 0.1662 / 0.1803 / 0.1732 |

**inventory + intrinsics exact**

| transitions | X0 | X1 [P5: admissible (owner ruling 2026-12-26)] |
|---|---|---|
| 49,152 | 0.8768 / 0.8821 / 0.8794 | 0.8788 / 0.8859 / 0.8824 |
| 98,304 | 0.8817 / 0.8859 / 0.8838 | 0.8842 / 0.8866 / 0.8854 |
| 200,704 | 0.8905 / 0.8893 / 0.8899 | 0.8883 / 0.8864 / 0.8873 |
| 401,408 | 0.8896 / 0.8777 / 0.8836 | 0.8886 / 0.8813 / 0.8850 |
| 700,416 | 0.8885 / 0.8967 / 0.8926 | 0.8902 / 0.8997 / 0.8950 |

## Time (PC CPU, 3 threads per seed, both seeds in parallel, other jobs on the machine)

Fit seconds of all targets per refit; `predict` = scoring of the rollouts up to the next refit (all refits summed).

| refit at rollout (rows) | X0 7400 | X0 7401 | X1 7400 | X1 7401 |
|---|---|---|---|---|
| 12 (49,152) | 49 | 46 | 56 | 54 |
| 24 (98,304) | 116 | 111 | 133 | 126 |
| 49 (200,704) | 201 | 197 | 233 | 232 |
| 73 (299,008) | 375 | 353 | 521 | 497 |
| 98 (401,408) | 553 | 541 | 628 | 601 |
| 122 (499,712) | 627 | 676 | 685 | 690 |
| 146 (598,016) | 901 | 881 | 1090 | 1081 |
| 171 (700,416) | 934 | 832 | 996 | 961 |
| 195 (798,720) | 918 | 916 | 1089 | 1115 |
| 220 (901,120) | 969 | 928 | 1066 | 1124 |
| **total fit** | 5641 | 5481 | 6496 | 6480 |
| total predict | 102 | 96 | 97 | 93 |

Job wall time (features + both arms): 12,386 s (seed 7400), 12,210 s (seed 7401).

## Size (last refit, all targets; README convention: 2 per split + 1 per leaf)

|  | X0 7400 | X0 7401 | X1 7400 | X1 7401 |
|---|---|---|---|---|
| trees | 11,000 | 11,000 | 11,000 | 11,000 |
| splits | 396,076 | 397,343 | 349,973 | 349,253 |
| leaves | 407,076 | 408,343 | 360,973 | 360,253 |
| nodes | 803,152 | 805,686 | 710,946 | 709,506 |
| tree_values | 1,199,228 | 1,203,029 | 1,060,919 | 1,058,759 |
| params_total (policy + tree_values) | 2,453,586 | 2,457,387 | 2,315,277 | 2,313,117 |

## Most important features, X0

Last refit, share of the total split gain of the target's model. `cell(r,c)` = view cell (row 0-6, column 0-8; the agent is (3,4)).

| event type (model) | seed 7400 | seed 7401 |
|---|---|---|
| make_wood_pickaxe (`inv_wood_pickaxe`) | inv:wood 20 %, action:make_wood_pickaxe 19 %, cell(3,3):table 13 %, cell(2,3):table 11 %, cell(4,5):table 9 % | inv:wood 22 %, action:make_wood_pickaxe 22 %, cell(2,4):table 16 %, cell(4,4):table 10 %, cell(3,5):table 8 % |
| make_stone_pickaxe (`inv_stone_pickaxe`) | action:make_stone_pickaxe 53 %, inv:wood 28 %, action:sleep 4 %, action:right 3 %, action:make_wood_pickaxe 3 % | inv:wood 39 %, inv:wood_pickaxe 13 %, inv:stone 12 %, intr:drink 9 %, action:right 9 % |
| make_wood_sword (`inv_wood_sword`) | inv:wood 24 %, action:make_wood_sword 23 %, cell(3,3):table 19 %, sleeping 8 %, cell(2,5):table 7 % | action:make_wood_sword 24 %, inv:wood 20 %, cell(3,3):table 14 %, cell(2,5):table 13 %, cell(3,5):table 10 % |
| make_stone_sword (`inv_stone_sword`) | action:make_stone_sword 60 %, inv:wood 39 %, dir:left 0 %, inv:wood_pickaxe 0 %, action:do 0 % | action:make_stone_sword 34 %, inv:stone 19 %, inv:wood 6 %, cell(2,5):table 5 %, cell(2,3):table 5 % |
| make_iron_pickaxe / make_iron_sword (`inv_iron_pickaxe`) | constant in the training rows: no model | constant in the training rows: no model |
| place_* (front-cell model, also covers every movement) (`front`) | action:left 4 %, cell(3,3):grass 4 %, action:up 4 %, cell(3,2):water 3 %, action:down 3 % | action:left 5 %, cell(2,2):water 4 %, action:up 4 %, action:down 3 %, action:do 3 % |
| collect_wood (`inv_wood`) | action:do 32 %, action:place_table 14 %, inv:wood 9 %, action:make_wood_sword 6 %, dir:left 5 % | action:do 31 %, action:place_table 14 %, dir:up 8 %, inv:wood 8 %, action:make_wood_sword 6 % |
| collect_stone (`inv_stone`) | inv:wood_pickaxe 23 %, action:do 23 %, inv:stone 19 %, action:up 3 %, dir:up 3 % | inv:wood_pickaxe 26 %, action:do 23 %, inv:stone 20 %, dir:down 2 %, action:left 2 % |
| collect_coal (`inv_coal`) | cell(2,4):coal 24 %, dir:up 21 %, cell(1,4):stone 16 %, cell(3,3):stone 13 %, cell(0,5):iron 8 % | cell(4,4):stone 45 %, action:do 18 %, cell(4,4):path 15 %, cell(4,3):stone 14 %, inv:wood_pickaxe 4 % |
| collect_iron (`inv_iron`) | inv:stone_pickaxe 22 %, action:do 11 %, inv:stone 8 %, cell(4,4):iron 8 %, inv:wood_sword 6 % | inv:stone_pickaxe 19 %, intr:energy 12 %, action:do 11 %, inv:stone 8 %, cell(2,4):iron 6 % |
| collect_diamond (`inv_diamond`) | constant in the training rows: no model | constant in the training rows: no model |
| drink_water (`intr_drink`) | light 26 %, intr:drink 20 %, action:do 15 %, intr:food 8 %, intr:energy 7 % | light 28 %, intr:drink 21 %, action:do 14 %, intr:energy 8 %, intr:food 4 % |
| (reward) (`reward`) | inv:wood 14 %, sleeping 12 %, light 6 %, inv:wood_pickaxe 5 %, action:place_plant 5 % | inv:wood 14 %, inv:sapling 9 %, sleeping 8 %, light 7 %, action:do 6 % |

## Most important features, X1 [P5: admissible (owner ruling 2026-12-26)]

Last refit, share of the total split gain of the target's model. `cell(r,c)` = view cell (row 0-6, column 0-8; the agent is (3,4)).

| event type (model) | seed 7400 | seed 7401 |
|---|---|---|
| make_wood_pickaxe (`inv_wood_pickaxe`) | count:stone 31 %, count:table 20 %, inv:wood 10 %, front:stone 10 %, action:make_wood_pickaxe 7 % | sleeping 45 %, count:table 19 %, inv:wood 12 %, count:grass 12 %, action:make_wood_pickaxe 4 % |
| make_stone_pickaxe (`inv_stone_pickaxe`) | action:make_stone_pickaxe 65 %, inv:stone 15 %, count:table 15 %, inv:wood 4 %, cell(2,6):grass 0 % | has_increased:stone 44 %, intr:energy 16 %, count:table 16 %, inv:stone 12 %, cell(3,4):grass 6 % |
| make_wood_sword (`inv_wood_sword`) | count:table 19 %, has_increased:energy 18 %, inv:wood 16 %, count:grass 13 %, inv:wood_pickaxe 9 % | count:table 26 %, inv:wood 21 %, intr:food 15 %, has_increased:energy 11 %, action:make_wood_sword 9 % |
| make_stone_sword (`inv_stone_sword`) | count:table 29 %, inv:stone 26 %, action:make_stone_sword 19 %, inv:wood 14 %, inv:wood_pickaxe 11 % | action:make_stone_sword 37 %, inv:stone 16 %, count:table 14 %, inv:wood 4 %, cell(2,3):table 3 % |
| make_iron_pickaxe / make_iron_sword (`inv_iron_pickaxe`) | constant in the training rows: no model | constant in the training rows: no model |
| place_* (front-cell model, also covers every movement) (`front`) | front:grass 11 %, count:water 7 %, count:stone 5 %, action:do 5 %, front:sand 4 % | front:grass 10 %, front:water 7 %, action:do 5 %, count:stone 4 %, front:sand 4 % |
| collect_wood (`inv_wood`) | front:tree 44 %, action:place_table 14 %, inv:wood 12 %, count:table 10 %, action:do 5 % | front:tree 45 %, action:place_table 15 %, inv:wood 10 %, count:table 9 %, action:make_wood_sword 5 % |
| collect_stone (`inv_stone`) | front:stone 31 %, inv:stone 20 %, has_increased:stone 14 %, inv:wood_pickaxe 10 %, action:do 5 % | front:stone 29 %, inv:stone 21 %, inv:wood_pickaxe 15 %, has_increased:stone 11 %, action:do 4 % |
| collect_coal (`inv_coal`) | cell(3,3):coal 45 %, inv:wood_pickaxe 9 %, count:coal 7 %, front:coal 7 %, cell(0,6):grass 6 % | front:coal 62 %, count:coal 15 %, action:do 12 %, inv:wood_pickaxe 3 %, front:stone 3 % |
| collect_iron (`inv_iron`) | front:iron 24 %, inv:stone_pickaxe 21 %, action:do 12 %, count:iron 9 %, inv:stone 6 % | front:iron 25 %, inv:stone_pickaxe 21 %, action:do 10 %, inv:stone 7 %, has_decreased:stone 7 % |
| collect_diamond (`inv_diamond`) | constant in the training rows: no model | constant in the training rows: no model |
| drink_water (`intr_drink`) | light 25 %, front:water 21 %, intr:drink 15 %, action:do 5 %, has_decreased:food 5 % | light 26 %, front:water 20 %, intr:drink 15 %, action:do 6 %, has_decreased:drink 5 % |
| (reward) (`reward`) | sleeping 11 %, inv:wood 10 %, action:do 7 %, has_increased:wood 6 %, inv:sapling 6 % | sleeping 10 %, inv:wood 9 %, inv:sapling 8 %, has_increased:wood 6 %, action:do 6 % |

## Files

[results/E1/X0__s7400.json](results/E1/X0__s7400.json), [X0__s7401](results/E1/X0__s7401.json), [X1__s7400](results/E1/X1__s7400.json), [X1__s7401](results/E1/X1__s7401.json)
(schema v2; per refit: fit time, classes, size, importance). The refit states with the sums per rollout stay on the PC in `/root/dpod/out/t046/trees/`.
