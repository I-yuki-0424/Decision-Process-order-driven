# t052-smoke2: second smoke, checks and time projection

TASK-20261230-052, 2026-12-30. Kernel `bfloat16/dpod-t052-smoke2` (private, 2 x T4), commit `07763bde` (`origin/main`, clean), `jobs/t052-smoke.json` unchanged, 98,304 env steps, seed 8091 (test 8473). Threshold rule of README amendment 2. **The scores decide nothing and are not compared or interpreted.** Not ingested into MLflow. Files: `results/SMOKE2/` (result JSONs, logs, kernel environment; no parameters). `fetch` exit 0 (5 result files, 5 parameter files).

**Verdict: P0, R2, L2, R4, L4 all pass.**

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
| new fields of section 8 and amendment 2 | not applicable | all | all | all | all |
| `commit_f`, evaluation (R +-0.05, L +-0.10) | - | 0.516 pass | 0.436 pass | 0.514 pass | 0.500 pass |
| training f: R `train_commit_f_post` +-0.03, L `train_thr_f` +-0.05 | - | 0.523 pass | 0.527 pass | 0.520 pass | 0.512 pass |
| `train_coin_share` (R: 1; L: 0.10 +-0.02) | - | 1.0 | 0.101 | 1.0 | 0.101 |
| `acting_macs_rel` | - | 0.840 (<= 0.90) | 0.886 (= value from its decisions) | 0.720 (<= 0.75) | 0.733 (= value from its decisions; limit not tested) |
| `chk_labels_total` (at least 1,000) | - | 25,185 | 25,149 | 12,054 | 11,873 |
| `eval_harm_rank_corr` finite | - | yes | yes | yes | yes |
| `eval_harm_actual_mean` above 0 | - | 0.601 | 0.302 | 2.232 | 1.389 |
| `eval_accept0` present, its `commit_f` | - | 0.0 | 0.0 | 0.0 | 0.0 |
| L: `chk_level` strictly between p/2 and 2p (by more than 1e-6) | - | - | 0.3594 in (0.1757, 0.7027) pass | - | 0.2297 in (0.1066, 0.4262) pass |
| **verdict** | **pass** | **pass** | **pass** | **pass** | **pass** |

Null fields: `gate_id` everywhere, `train_thr_f` in R2 and R4. Both are expected. Parameter counts equal those registered.

## Beside the table, no pass rule

**Evaluation f, L minus R**

| k | L `commit_f` | R `commit_f` | L - R | below -0.02 |
|---|---|---|---|---|
| 2 | 0.436 | 0.516 | **-0.081** | **yes: warning that reading 1 may end as "f not matched"** |
| 4 | 0.500 | 0.514 | -0.014 | no |

L2's evaluation f is 0.084 below 0.52 (limit 0.10) although its training f is 0.527. One seed of a short training; not interpreted further.

**Level a** (`chk_level_curve`, 10 bins; R computes it and ignores it)

| arm | curve | `chk_level` |
|---|---|---|
| L2 | 0.354, 0.352, 0.351, 0.390, 0.408, 0.381, 0.393, 0.391, 0.394, 0.372 | 0.359 |
| L4 | 0.216, 0.241, 0.254, 0.240, 0.259, 0.264, 0.249, 0.248, 0.237, 0.230 | 0.230 |
| R2 | 0.354, 0.367, 0.401, 0.386, 0.388, 0.390, 0.380, 0.386, 0.372, 0.362 | 0.358 |
| R4 | 0.216, 0.240, 0.256, 0.229, 0.231, 0.230, 0.233, 0.240, 0.219, 0.218 | 0.211 |

## Time

| arm | `train_seconds` | `wall_seconds` | job wall in the kernel | projection at 1M, s | `sec` set |
|---|---|---|---|---|---|
| P0 | 100.6 | 182.3 | 188 | 421 | 450 |
| R2 | 113.9 | 217.6 | 223 | 780 | 800 |
| L2 | 117.2 | 216.7 | 221 | 771 | 800 |
| R4 | 120.7 | 225.6 | 232 | 861 | 900 |
| L4 | 111.8 | 197.7 | 202 | 578 | 600 |

* **Projection** (README section 10): 421 + 10.17 x max(0, wall of the arm - wall of P0). Sum over the arms 3,411 s. 10 x 3,411 / 2 / 3600 = 4.74 h, plus 0.1 h for each of the two kernels = **4.94 session hours**.
* Under 9 hours: **all 10 seeds 8100-8109 stay.** `report.py` is unchanged.
* `jobs/t052-a.json` and `t052-b.json` were regenerated with `make_jobs.py`; only `sec` changed. Expected load per GPU: 8,800 to 8,950 s (2.5 h).
* The projection rests on one run per arm; differences between arms include machine noise.

## `report.py` before the runs

In a scratch copy of this directory with `results/SMOKE`, `results/SMOKE2` and 50 made-up result files (the second smoke's JSONs with changed seeds and step counts), `report.py` ended with code 0 and printed its tables (T1 to T10). None of those files is committed.

## Quota and queue

| when (JST) | GPU used | left of 30 h |
|---|---|---|
| 2026-12-30 18:15, before the push | 16.83 h | 13.17 h |
| 2026-12-30 18:59, after the run | 17.02 h | 12.98 h |

Refresh 2027-01-02 09:00 JST. The 4.94 projected hours fit. Pushed 18:15:48, first seen running 18:47:43 (queued about 31 min), complete 18:59:01. Jobs took 612 s of kernel time after set-up.
