# t052-smoke: checks and time projection

TASK-20261230-052, 2026-12-30. Kernel `bfloat16/dpod-t052-smoke` (private, 2 x T4), commit `088ee750`, 98,304 env steps, seed 8091 (test 8473). All five arms had GO in [REVIEW.md](REVIEW.md). **The scores decide nothing and are not compared or interpreted.** Not ingested into MLflow. Files: `results/SMOKE/` (result JSONs, logs, kernel environment; no parameters). `fetch` exit 0 (5 result files, 5 parameter files).

**Verdict: P0, R2, L2, R4 pass. L4 FAILS** the training-f rule of README section 10. **The 50 runs must not be pushed yet** (amendment 1).

## Checks

| check | P0 | R2 | L2 | R4 | L4 |
|---|---|---|---|---|---|
| run ended with code 0 | yes | yes | yes | yes | yes |
| `result_schema.validate()` missing fields | none | none | none | none | none |
| values finite (except the SE of one seed, `NaN`) | yes | yes | yes | yes | yes |
| `env_steps_total` | 98,304 | 98,304 | 98,304 | 98,304 | 98,304 |
| `phase` / `gate_id` / `gate_eligible` | 5 / null / false | same | same | same | same |
| protocol and arm name of section 1 | yes | yes | yes | yes | yes |
| `params_total` | 1,254,358 | 1,368,297 | 1,368,297 | 1,383,785 | 1,383,785 |
| `params_deployed` | 879,763 | 993,702 | 993,702 | 1,009,190 | 1,009,190 |
| new fields of section 8 | not applicable | all | all | all | all |
| `commit_f`, evaluation (R +-0.05, L +-0.10) | - | 0.516 pass | 0.469 pass | 0.514 pass | 0.458 pass |
| training f: R `train_commit_f_post` +-0.03, L `train_thr_f` +-0.05 | - | 0.522 pass | 0.477 pass | 0.520 pass | **0.466 FAIL** |
| `train_coin_share` (R: 1; L: 0.10 +-0.02) | - | 1.0 | 0.101 | 1.0 | 0.101 |
| `acting_macs_rel` | - | 0.840 (<= 0.90) | 0.867 (= value from its decisions) | 0.720 (<= 0.75) | 0.770 (= value from its decisions; limit not tested) |
| `chk_labels_total` (at least 1,000) | - | 25,154 | 24,104 | 12,049 | 11,385 |
| `eval_harm_rank_corr` finite | - | yes | yes | yes | yes |
| `eval_harm_actual_mean` above 0 | - | 0.385 | 0.453 | 1.237 | 1.588 |
| `eval_accept0` present, its `commit_f` | - | 0.0 | 0.0 | 0.0 | 0.0 |
| **verdict** | **pass** | **pass** | **pass** | **pass** | **FAIL** |

Null fields: `gate_id` everywhere, `train_thr_f` in R2 and R4. Both are expected. Parameter counts equal those registered.

## The L4 failure

* Rule: `train_thr_f` within 0.05 of 0.52. L4: 0.4656, so 0.054 below (0.004 past the limit). `train_commit_f_post` 0.466, evaluation `commit_f` 0.458.
* L2 passes with little room: `train_thr_f` 0.4774, 0.007 inside the limit.
* No code defect is known. The review (section 6) said before the run that L can miss f without one.
* Probable cause, an inference from the curves and not tested: theta is the quantile of one rollout and is used in the next one, while the predicted harm is still rising. L4 `chk_threshold_curve` (10 bins): 0.03, 0.38, 0.72, 0.99, 1.33, 1.50, 1.63, 1.67, 1.76, 1.78. Fewer proposals then fall under the older theta. Whether this goes away over 244 updates is not known.
* What section 10 requires next: a dated amendment with a new threshold rule before any of the 50 runs (a change of the learner, so code, review of it, and the smoke again on seed 8091). Not done here.

## Time

| arm | `train_seconds` | `wall_seconds` | job wall in the kernel | projection at 1M, s | `sec` set |
|---|---|---|---|---|---|
| P0 | 104.7 | 190.4 | 197 | 421 | 450 |
| R2 | 119.0 | 223.6 | 228 | 759 | 800 |
| L2 | 118.4 | 218.6 | 223 | 708 | 750 |
| R4 | 122.4 | 228.6 | 236 | 810 | 850 |
| L4 | 116.4 | 202.6 | 207 | 545 | 600 |

* **Registered projection** (README section 10): 421 + 10.17 x max(0, wall of the arm - wall of P0). Sum over the arms 3,243 s. 10 x 3,243 / 2 / 3600 = 4.50 h, plus 0.1 h for each of the two kernels = **4.70 session hours**.
* Under 9 hours: **all 10 seeds 8100-8109 stay.** `report.py` is unchanged.
* Each of `t052-a` and `t052-b` is expected to load one GPU for about 8,700 s (2.4 h).
* The projection rests on one run per arm; the differences between arms include machine noise (L4 is below R2 although it does more work per check). A new threshold rule may change L's time; project again after the repeated smoke.

## Quota and queue

| when (JST) | GPU used | left of 30 h |
|---|---|---|
| 2026-12-30 13:59, before the push | 16.41 h | 13.59 h |
| 2026-12-30 14:15, after the run | 16.60 h | 13.40 h |

Refresh 2027-01-02 09:00 JST. The 4.70 projected hours fit. A repeated smoke costs about 0.2 h.

Pushed 13:59:54, first seen running 14:03:04 (queued about 2 to 3 min), complete 14:15:23. Jobs took 627 s of kernel time after set-up. No kernel named `dpod-t052-*` existed before the push.

## Note, 2026-12-30: the "probable cause" above is wrong

Theta is not late: it is computed with the parameters that act in the next rollout. Measured cause: theta is taken on the states the check was just trained on, where its predictions are lower than on fresh states. See [DIAGNOSIS.md](DIAGNOSIS.md), sections 3 and 4. The text above is left as it was.
