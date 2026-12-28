# t051-smoke: checks and time projection

TASK-20261228-051, 2026-12-28. Kernel `bfloat16/dpod-t051-smoke` (private, 2 x T4), commit `e3e01c63`, 98,304 env steps, seed 8090 (test 8472). All four arms had GO in [REVIEW.md](REVIEW.md). **The scores decide nothing and are not compared.** Not ingested into MLflow. Files: `results/SMOKE/` (result JSONs, logs, kernel environment; no parameters).

**Verdict: pass for all four arms.** `fetch` exit 0 (4 result files, 4 parameter files).

## Checks

| check | P0 | P1 | P2 | P4 |
|---|---|---|---|---|
| run finished (rc 0) | yes | yes | yes | yes |
| values finite (except the SE of one seed, `NaN`) | yes | yes | yes | yes |
| `result_schema.validate()` missing fields | none | none | none | none |
| `env_steps_total` | 98,304 | 98,304 | 98,304 | 98,304 |
| `phase` / `gate_id` / `gate_eligible` | 5 / null / false | same | same | same |
| `params_total` | 1,254,358 | 1,254,375 | 1,324,519 | 1,329,127 |
| `env_steps_auxiliary` | 0 | 1,671,168 = 17 x 98,304 | 0 | 0 |

* P1: `branch_match` = 1.0. The 11 scales of the unmasked actions moved from 0 (0.024 to 0.220); the 6 masked ones are 0. `eval_branch_steps` = 2,176,000.
* P2: `commit_f` = 0.502 (training 0.502). P4: 0.499 (training 0.499).
* Parameter counts equal those of README section 1.

## Time

| arm | `train_seconds` | `wall_seconds` | job wall in the kernel | registered projection at 1M | upper bound at 1M | `sec` set |
|---|---|---|---|---|---|---|
| P0 | 103.6 | 196.3 | 200 | 425 | 1,199 | 450 |
| P1 | 128.3 | 253.6 | 258 | 1,009 | 1,501 | 1,050 |
| P2 | 113.0 | 214.1 | 218 | 606 | 1,308 | 650 |
| P4 | 114.3 | 198.2 | 202 | 445 | 1,293 | 450 |

* **Registered projection** (README section 7): 425 + 10.17 x max(0, wall of the arm - wall of P0). 10 seeds: 3.45 h, plus 0.1 h per kernel = **3.65 session hours**.
* **Upper bound:** 10.17 x `train_seconds` (compilation included, so too high), plus the rest of the wall (evaluation and set-up) x 1.56 for longer episodes (block Z arm Z2 mean 253.7 ticks, smoke P0 162.9). 10 seeds: **7.6 session hours**. It is loose: for P0 it gives 1,199 s against 425 s measured for Z2.
* Both are under 12 hours. **All 10 seeds 8000-8009 stay.**
* `sec` only serves to skip a job that would pass the 11-hour limit. Expected load is about 6,500 s per GPU and kernel.

## Quota

Read on 2026-12-28 at about 20:08 JST, before the push: GPU 13.38 h used, **16.62 h left** of 30 h, refresh 2027-01-02 09:00 JST. Not read again; the smoke jobs took about 9 minutes of kernel time after set-up. Both projections fit. Read it again before each push (README section 7).

The smoke kernel was queued for about 1 h 35 min.
