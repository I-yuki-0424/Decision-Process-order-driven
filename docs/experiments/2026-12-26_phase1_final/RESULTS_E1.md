# E1 extension: the predictor comparison on 4 seeds (TASK-20261226-048, b10)

**Diagnostics, no gate.** Rules: [TASK-046 README](../2026-12-23_predictor_ab_oracle_limits/README.md) and section 2 of [README.md](README.md). Written by `report_e1.py` from the result files; do not edit by hand. `python3 docs/experiments/2026-12-26_phase1_final/report_e1.py --check` compares every line with them.

## Result

**No verdict changed from 2 to 4 seeds. W2 and X1 are sufficient, W0 and X0 are not.** The two new seeds alone give the same verdicts.

* **X0 fails only the reward line:** MSE ratio 0.385, line 0.30. W0 misses all four lines.
* **X1 has the lowest reward error:** 0.174, against 0.254 for W2.
* **W2's tightest line is reward.** Its worst seed (7403) has 0.275. At 200k-300k transitions its mean is 0.325, above the line (exploratory).
* **Iron is still mostly missed and stone tools are unreliable; the pooled lines hide it.** Of 53 successful iron collections W2 predicts 2 and X1 6.
* X1 is "P5: admissible (owner ruling 2026-12-26)" and stays the owner's choice for the later phases. E3 stays NO-GO.

## Sources

* W0 and W2, seeds 7400-7401: `results/E1` of TASK-046 (Kaggle T4). W0 and W2, seeds 7402-7403: [results/E1](results/E1) here (Kaggle T4).
* X0 and X1, seeds 7400-7403: [results/E1](results/E1) here (Kaggle CPU). The old PC values are shown below and are not in any mean.
* **W1 stays at 2 seeds** (7400-7401). It is shown for context and is not compared with the 4-seed means.
* The quota rule was not triggered ([SMOKE.md](SMOKE.md)): neither W0 nor the extension was dropped, so n = 4.
* Range: updates 172-244, 299,008 transitions per seed. A transition is scored only by a model that has not trained on it.
* `reward_pct` in the predictor files is the logging policy's, not a score of the predictor. It is not used here.

## Scores against the registered lines

SE = sample SD / sqrt(n). The lines are applied to the unrounded mean.

| metric and line | arm | 7400 | 7401 | 7402 | 7403 | mean ± SE | met |
| --- | --- | --- | --- | --- | --- | --- | --- |
| success accuracy >= 0.95 | W0 | 0.7100 | 0.7238 | 0.7083 | 0.7102 | 0.7131 ± 0.0036 | **no** |
| success accuracy >= 0.95 | W1 (2 seeds) | 0.8790 | 0.8788 | - | - | 0.8789 ± 0.0001 | **no** |
| success accuracy >= 0.95 | W2 | 0.9950 | 0.9952 | 0.9945 | 0.9955 | 0.9951 ± 0.0002 | yes |
| success accuracy >= 0.95 | X0 | 0.9920 | 0.9893 | 0.9958 | 0.9959 | 0.9933 ± 0.0016 | yes |
| success accuracy >= 0.95 | X1 | 0.9918 | 0.9923 | 0.9961 | 0.9939 | 0.9935 ± 0.0010 | yes |
| reward MSE ratio <= 0.30 | W0 | 0.5559 | 0.4918 | 0.5169 | 0.5451 | 0.5274 ± 0.0144 | **no** |
| reward MSE ratio <= 0.30 | W1 (2 seeds) | 0.4375 | 0.4245 | - | - | 0.4310 ± 0.0065 | **no** |
| reward MSE ratio <= 0.30 | W2 | 0.2513 | 0.2468 | 0.2450 | 0.2748 | 0.2545 ± 0.0069 | yes |
| reward MSE ratio <= 0.30 | X0 | 0.3814 | 0.3758 | 0.3862 | 0.3970 | 0.3851 ± 0.0045 | **no** |
| reward MSE ratio <= 0.30 | X1 | 0.1652 | 0.1746 | 0.1632 | 0.1924 | 0.1738 ± 0.0067 | yes |
| inventory + intrinsics exact >= 0.80 | W0 | 0.5742 | 0.6067 | 0.6438 | 0.6074 | 0.6080 ± 0.0142 | **no** |
| inventory + intrinsics exact >= 0.80 | W1 (2 seeds) | 0.7586 | 0.7706 | - | - | 0.7646 ± 0.0060 | **no** |
| inventory + intrinsics exact >= 0.80 | W2 | 0.8951 | 0.8990 | 0.8925 | 0.8973 | 0.8960 ± 0.0014 | yes |
| inventory + intrinsics exact >= 0.80 | X0 | 0.8890 | 0.8919 | 0.8872 | 0.8875 | 0.8889 ± 0.0011 | yes |
| inventory + intrinsics exact >= 0.80 | X1 | 0.8914 | 0.8946 | 0.8881 | 0.8892 | 0.8908 ± 0.0014 | yes |
| success recall >= 0.95 (added) | W0 | 0.5453 | 0.5857 | 0.5538 | 0.5166 | 0.5504 ± 0.0142 | **no** |
| success recall >= 0.95 (added) | W1 (2 seeds) | 0.8153 | 0.8218 | - | - | 0.8185 ± 0.0032 | **no** |
| success recall >= 0.95 (added) | W2 | 0.9925 | 0.9934 | 0.9923 | 0.9934 | 0.9929 ± 0.0003 | yes |
| success recall >= 0.95 (added) | X0 | 0.9889 | 0.9850 | 0.9961 | 0.9956 | 0.9914 ± 0.0027 | yes |
| success recall >= 0.95 (added) | X1 | 0.9879 | 0.9889 | 0.9946 | 0.9917 | 0.9908 ± 0.0015 | yes |

## Verdicts: 2 seeds, 4 seeds, and the new seeds alone

Owner's line = the first three metrics. Sufficient = the owner's line and the added success recall. "Old" uses the TASK-046 files, for the trees the PC values.

| arm | owner's line, 4 seeds | added recall, 4 seeds | **sufficient, 4 seeds** | old, 7400-7401 | new, 7402-7403 | any line changed |
| --- | --- | --- | --- | --- | --- | --- |
| W0 | **no** | **no** | **no** | **no** | **no** | no |
| W2 | yes | yes | yes | yes | yes | no |
| X0 | **no** | yes | **no** | **no** | **no** | no |
| X1 | yes | yes | yes | yes | yes | no |

Means of the two pairs of seeds (7400-7401 / 7402-7403):

| arm | success accuracy >= 0.95 | reward MSE ratio <= 0.30 | inventory + intrinsics exact >= 0.80 | success recall >= 0.95 (added) |
| --- | --- | --- | --- | --- |
| W0 | 0.7169 / 0.7092 | 0.5238 / 0.5310 | 0.5904 / 0.6256 | 0.5655 / 0.5352 |
| W2 | 0.9951 / 0.9950 | 0.2490 / 0.2599 | 0.8971 / 0.8949 | 0.9930 / 0.9929 |
| X0 | 0.9907 / 0.9959 | 0.3786 / 0.3916 | 0.8905 / 0.8874 | 0.9869 / 0.9958 |
| X1 | 0.9920 / 0.9950 | 0.1699 / 0.1778 | 0.8930 / 0.8886 | 0.9884 / 0.9931 |

The old seeds had already given these verdicts, so only the new pair is fresh evidence. It is 2 seeds.

## Trees: old PC values beside the new Kaggle values

| arm | seed | success accuracy >= 0.95, PC / Kaggle | reward MSE ratio <= 0.30, PC / Kaggle | inventory + intrinsics exact >= 0.80, PC / Kaggle | success recall >= 0.95 (added), PC / Kaggle |
| --- | --- | --- | --- | --- | --- |
| X0 | 7400 | 0.9920 / 0.9920 | 0.3814 / 0.3814 | 0.8890 / 0.8890 | 0.9889 / 0.9889 |
| X0 | 7401 | 0.9893 / 0.9893 | 0.3758 / 0.3758 | 0.8919 / 0.8919 | 0.9850 / 0.9850 |
| X1 | 7400 | 0.9918 / 0.9918 | 0.1652 / 0.1652 | 0.8914 / 0.8914 | 0.9879 / 0.9879 |
| X1 | 7401 | 0.9923 / 0.9923 | 0.1746 / 0.1746 | 0.8946 / 0.8946 | 0.9889 / 0.9889 |

All stored scores of these four runs are identical on both lanes, not only the four above. This shows that the tree runs repeat; it adds no evidence about new data.

## Recall per event type

Share of the successful attempts that the arm predicts as a success. `found / successes (recall)`; "-" = no success in that log, so no recall. No line is registered for single types.

**`collect_iron`**, attempts 403 / 306 / 243 / 312:

| arm | 7400 | 7401 | 7402 | 7403 | all four logs |
| --- | --- | --- | --- | --- | --- |
| W0 | 1 / 17 (5.9 %) | 0 / 24 (0.0 %) | - | 0 / 12 (0.0 %) | 1 / 53 (1.9 %) |
| W2 | 0 / 17 (0.0 %) | 1 / 24 (4.2 %) | - | 1 / 12 (8.3 %) | 2 / 53 (3.8 %) |
| X0 | 0 / 17 (0.0 %) | 1 / 24 (4.2 %) | - | 0 / 12 (0.0 %) | 1 / 53 (1.9 %) |
| X1 | 1 / 17 (5.9 %) | 5 / 24 (20.8 %) | - | 0 / 12 (0.0 %) | 6 / 53 (11.3 %) |

**`collect_coal`**, attempts 864 / 674 / 631 / 340:

| arm | 7400 | 7401 | 7402 | 7403 | all four logs |
| --- | --- | --- | --- | --- | --- |
| W0 | 25 / 377 (6.6 %) | 19 / 330 (5.8 %) | 9 / 261 (3.4 %) | 4 / 205 (2.0 %) | 57 / 1173 (4.9 %) |
| W2 | 358 / 377 (95.0 %) | 306 / 330 (92.7 %) | 223 / 261 (85.4 %) | 189 / 205 (92.2 %) | 1076 / 1173 (91.7 %) |
| X0 | 355 / 377 (94.2 %) | 308 / 330 (93.3 %) | 254 / 261 (97.3 %) | 183 / 205 (89.3 %) | 1100 / 1173 (93.8 %) |
| X1 | 366 / 377 (97.1 %) | 319 / 330 (96.7 %) | 251 / 261 (96.2 %) | 205 / 205 (100.0 %) | 1141 / 1173 (97.3 %) |

**`make_stone_pickaxe`**, attempts 4639 / 6815 / 1250 / 8887:

| arm | 7400 | 7401 | 7402 | 7403 | all four logs |
| --- | --- | --- | --- | --- | --- |
| W0 | 37 / 341 (10.9 %) | 182 / 618 (29.4 %) | 1 / 29 (3.4 %) | 15 / 315 (4.8 %) | 235 / 1303 (18.0 %) |
| W2 | 273 / 341 (80.1 %) | 540 / 618 (87.4 %) | 13 / 29 (44.8 %) | 221 / 315 (70.2 %) | 1047 / 1303 (80.4 %) |
| X0 | 78 / 341 (22.9 %) | 42 / 618 (6.8 %) | 1 / 29 (3.4 %) | 188 / 315 (59.7 %) | 309 / 1303 (23.7 %) |
| X1 | 95 / 341 (27.9 %) | 265 / 618 (42.9 %) | 3 / 29 (10.3 %) | 143 / 315 (45.4 %) | 506 / 1303 (38.8 %) |

**`make_stone_sword`**, attempts 4045 / 1776 / 4102 / 665:

| arm | 7400 | 7401 | 7402 | 7403 | all four logs |
| --- | --- | --- | --- | --- | --- |
| W0 | 40 / 276 (14.5 %) | 0 / 47 (0.0 %) | 13 / 148 (8.8 %) | 0 / 6 (0.0 %) | 53 / 477 (11.1 %) |
| W2 | 218 / 276 (79.0 %) | 25 / 47 (53.2 %) | 64 / 148 (43.2 %) | 0 / 6 (0.0 %) | 307 / 477 (64.4 %) |
| X0 | 122 / 276 (44.2 %) | 4 / 47 (8.5 %) | 30 / 148 (20.3 %) | 0 / 6 (0.0 %) | 156 / 477 (32.7 %) |
| X1 | 115 / 276 (41.7 %) | 9 / 47 (19.1 %) | 55 / 148 (37.2 %) | 0 / 6 (0.0 %) | 179 / 477 (37.5 %) |

* **Iron:** 53 successes in four logs, none in 7402. The counts are too small to rank the arms.
* **Stone tools:** no arm is reliable. W2 finds 80.4 % of the stone pickaxes and 64.4 % of the stone swords, X1 38.8 % and 37.5 %. On 7402 W2 falls to 44.8 % and 43.2 %.
* **Coal** is learned: X1 97.3 %, W2 91.7 %.
* **Iron pickaxe, iron sword and diamond never succeed** in this range of any log (attempts, sum of four logs: `make_iron_pickaxe` 4,114, `make_iron_sword` 2,118, `collect_diamond` 130). Nothing is known about predicting them.

## Learning curve

Each point covers the 10 rollouts (40,960 transitions) after it. Mean of the seeds; W1 has 2 seeds, the other arms 4.

success accuracy >= 0.95:

| transitions | W0 | W1 (2 seeds) | W2 | X0 | X1 |
| --- | --- | --- | --- | --- | --- |
| 49,152 | 0.915 ± 0.004 | 0.916 ± 0.001 | 0.990 ± 0.001 | 0.991 ± 0.001 | 0.995 ± 0.001 |
| 98,304 | 0.844 ± 0.020 | 0.881 ± 0.000 | 0.989 ± 0.002 | 0.990 ± 0.001 | 0.993 ± 0.000 |
| 200,704 | 0.764 ± 0.010 | 0.890 ± 0.009 | 0.988 ± 0.002 | 0.994 ± 0.002 | 0.990 ± 0.003 |
| 401,408 | 0.703 ± 0.019 | 0.850 ± 0.000 | 0.989 ± 0.004 | 0.988 ± 0.004 | 0.994 ± 0.002 |
| 700,416 | 0.710 ± 0.018 | 0.885 ± 0.003 | 0.996 ± 0.001 | 0.996 ± 0.001 | 0.996 ± 0.001 |

reward MSE ratio <= 0.30:

| transitions | W0 | W1 (2 seeds) | W2 | X0 | X1 |
| --- | --- | --- | --- | --- | --- |
| 49,152 | 0.956 ± 0.003 | 0.848 ± 0.030 | 0.469 ± 0.011 | 0.668 ± 0.012 | 0.484 ± 0.029 |
| 98,304 | 0.928 ± 0.003 | 0.733 ± 0.014 | 0.408 ± 0.011 | 0.535 ± 0.016 | 0.347 ± 0.007 |
| 200,704 | 0.797 ± 0.008 | 0.568 ± 0.048 | 0.318 ± 0.012 | 0.434 ± 0.018 | 0.273 ± 0.005 |
| 401,408 | 0.640 ± 0.015 | 0.524 ± 0.027 | 0.305 ± 0.009 | 0.408 ± 0.010 | 0.210 ± 0.011 |
| 700,416 | 0.555 ± 0.019 | 0.438 ± 0.015 | 0.266 ± 0.008 | 0.393 ± 0.007 | 0.177 ± 0.006 |

inventory + intrinsics exact >= 0.80:

| transitions | W0 | W1 (2 seeds) | W2 | X0 | X1 |
| --- | --- | --- | --- | --- | --- |
| 49,152 | 0.111 ± 0.006 | 0.547 ± 0.026 | 0.893 ± 0.002 | 0.878 ± 0.003 | 0.880 ± 0.004 |
| 98,304 | 0.181 ± 0.011 | 0.621 ± 0.027 | 0.899 ± 0.001 | 0.884 ± 0.002 | 0.885 ± 0.002 |
| 200,704 | 0.378 ± 0.023 | 0.702 ± 0.018 | 0.906 ± 0.002 | 0.889 ± 0.001 | 0.887 ± 0.000 |
| 401,408 | 0.497 ± 0.014 | 0.676 ± 0.031 | 0.899 ± 0.003 | 0.884 ± 0.003 | 0.885 ± 0.002 |
| 700,416 | 0.586 ± 0.020 | 0.751 ± 0.001 | 0.898 ± 0.001 | 0.890 ± 0.002 | 0.893 ± 0.002 |

success recall >= 0.95 (added):

| transitions | W0 | W1 (2 seeds) | W2 | X0 | X1 |
| --- | --- | --- | --- | --- | --- |
| 49,152 | 0.097 ± 0.006 | 0.148 ± 0.007 | 0.898 ± 0.009 | 0.940 ± 0.006 | 0.961 ± 0.006 |
| 98,304 | 0.110 ± 0.008 | 0.257 ± 0.021 | 0.942 ± 0.004 | 0.952 ± 0.006 | 0.967 ± 0.004 |
| 200,704 | 0.143 ± 0.018 | 0.600 ± 0.008 | 0.954 ± 0.009 | 0.982 ± 0.005 | 0.973 ± 0.007 |
| 401,408 | 0.331 ± 0.007 | 0.669 ± 0.004 | 0.976 ± 0.010 | 0.987 ± 0.004 | 0.991 ± 0.001 |
| 700,416 | 0.476 ± 0.025 | 0.801 ± 0.011 | 0.993 ± 0.001 | 0.996 ± 0.001 | 0.995 ± 0.001 |

W0's accuracy falls because attempts fail less often as the policy improves: always predicting a failure scores 0.909 at the first point and 0.488 at the last. Early accuracy is therefore no sign of skill; recall is.

## Exploratory: W2 at 200k-300k transitions

Rollouts 50-73, where imagination would have started. **Exploratory: not registered, decides nothing.** The files hold this window and the whole log for W2 only.

| range | metric and line | 7400 | 7401 | 7402 | 7403 | mean ± SE | would meet the line |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 200k-300k | success accuracy >= 0.95 | 0.9818 | 0.9937 | 0.9866 | 0.9902 | 0.9881 ± 0.0025 | yes |
| 200k-300k | reward MSE ratio <= 0.30 | 0.3272 | 0.3020 | 0.3259 | 0.3431 | 0.3246 ± 0.0085 | **no** |
| 200k-300k | inventory + intrinsics exact >= 0.80 | 0.9025 | 0.9076 | 0.9052 | 0.9065 | 0.9055 ± 0.0011 | yes |
| 200k-300k | success recall >= 0.95 (added) | 0.9406 | 0.9772 | 0.9529 | 0.9669 | 0.9594 ± 0.0080 | yes |
| whole log | success accuracy >= 0.95 | 0.9901 | 0.9895 | 0.9909 | 0.9926 | 0.9908 ± 0.0007 | yes |
| whole log | reward MSE ratio <= 0.30 | 0.3273 | 0.3251 | 0.3219 | 0.3432 | 0.3294 ± 0.0047 | **no** |
| whole log | inventory + intrinsics exact >= 0.80 | 0.8912 | 0.8918 | 0.8889 | 0.8903 | 0.8905 ± 0.0006 | yes |
| whole log | success recall >= 0.95 (added) | 0.9775 | 0.9797 | 0.9786 | 0.9813 | 0.9792 ± 0.0008 | yes |

W2 misses the reward line in both ranges. The registered range (the last 30 % of training) is the one that favours it.

## What this does not show

* **Use inside imagination or planning.** Every score is one step ahead on the logging policy's own actions. No predictor was used by a policy.
* **Iron tools and diamond.** They never succeed in the scored range.
* **Why W2 beats W1 (on seeds 7400-7401).** W2 differs in the input representation, has 16 steps of context and reads out the reward differently. No run separates these, and W1 has 2 seeds.
* **Which part of X1 helps.** It adds relational features and episode memory together.
* **Trees against networks in general.** The arms train on different amounts of past data and one fixed setting each.
* **Independent evidence from four seeds.** Two of them had already been seen when the extension was registered.
