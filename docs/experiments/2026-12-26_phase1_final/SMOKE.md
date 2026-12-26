# Block Z smoke, saved-parameter check and quota projection (TASK-20261226-048, b1)

2026-12-26. Tuning seed 7600 (evaluation seed 7982), role `tune`, protocol `EP-A-mini`, no gate id. **The scores select nothing and change nothing.** Seeds 192-201 were not used.

**Verdict: all five commands pass. No defect, so no amendment to a command. The projection is under the quota, so nothing is dropped.**

## Runs

| kernel (private, 2 x T4) | jobs | job time | built from |
|---|---|---|---|
| `bfloat16/dpod-t048-smoke` | `jobs/t048-smoke.json` | 575 s (kernel 652 s) | `f0439b46`, clean, on `origin/main` |
| `bfloat16/dpod-t048-smoke-eval` | `jobs/t048-smoke-eval.json` (`eval_saved_params.py` on the first kernel's output) | 260 s (kernel 333 s) | same commit |

`t048-smoke-eval.json` was written for this check: a second kernel with `--kernel-source bfloat16/dpod-t048-smoke`, because the job format runs jobs in parallel and cannot order a follow-up.

## Pass or fail per command

| id | arm (= `MODEL_REGISTRY.yaml`) | env steps | `params_total` / `params_deployed` (= source file) | `validate()` | re-evaluation | `reward_pct` / `score_pct` (diagnostic) | `train_seconds` / wall s | result |
|---|---|---|---|---|---|---|---|---|
| Z0 | `gru256` | 98,304 | 875,538 / 809,489 | complete | identical | 20.08 / 3.31 | 77 / 161 | **pass** |
| Z1 | `gru256+ln+skip` | 98,304 | 1,012,884 / 879,763 | complete | identical | 20.56 / 3.55 | 93 / 187 | **pass** |
| Z2 | `gru256+ln+skip+tp1` | 98,304 | 1,254,358 / 879,763 | complete | identical | 20.03 / 3.49 | 100 / 188 | **pass** |
| Z3 | `gru256+ln+skip+tp1+lp1k3` | 98,304 | 1,521,622 / 879,763 | complete | identical | 20.61 / 3.44 | 100 / 194 | **pass** |
| Z4 | `tfgru64x2w128+mem+pa+hs+tp1h` | 98,304 | 484,117 / 283,410 | complete | identical | 19.39 / 3.59 | 130 / 214 | **pass** |

* **Config:** equals the source file named in the README except `total_steps` (100000). Keys missing in an old file were compared against the switched-off values of the README. `arm_kwargs` are equal.
* **Finite values:** every value is finite except `reward_pct_se` and `score_pct_se`, which are `NaN` because a file holds one seed (the SE of n=1 is undefined). Block Z writes one seed per file too, so its
  files will have the same two `NaN`: take the SE over the ten files. Python reads the files; a strict JSON parser does not.
* **Saved parameters:** five files returned; `sha256sum -c SHA256SUMS` passes. All five load and re-evaluate with a difference of exactly 0 in `reward_pct`, `score_pct`, the 22 rates and the episode length
  (`results/SMOKE/reeval.json`; same backend and packages, another kernel).
* **`kernel_env.json`:** returned by both kernels (`results/SMOKE/logs/`).
* **Files:** results, logs and `SHA256SUMS` in `results/SMOKE/`; the parameter files (Git LFS) in `output/phase1/final_t048/SMOKE/params/`, as for the E1 logs.
* **Queue:** the first kernel waited about 2 h before it started, the second about 2 h 10 min. Queue time costs no quota, but plan the calendar for it.

## Quota projection

**Read-out** (`kaggle quota`, 2026-12-26 20:53 JST): 30 h total, **2.90 h used, 27.10 h left**, refresh 2027-01-02 09:00 JST. It was 2.46 h used / 27.54 h left before this task's first GPU push. The 0.44 h
since then equals the three finished GPU kernels of this task (smoke 0.18, re-evaluation 0.09, E1 logs 0.16). CPU kernels (trees) use no GPU quota.

**Still to run, in session hours (two runs share a kernel):**

| item | basis | expected | upper bound |
|---|---|---|---|
| block Z, 50 runs | per seed: Z0-Z2 8 min, Z3 10 min, Z4 950 s (README; control about 7.5 min, Truck about 15 min) | 4.2 | 7.7 |
| E1 extension, W0 + W2, 2 seeds each | `jobs/t048-e1w.json`; W2 about 3.3 h | 3.7 | 6.9 |
| reruns, 38 runs (`t048-r1`, `t048-r2`, includes the lane check) | amendment 1 on `main` | 4.8 | 8.9 |
| 3 reproduction runs | arms not fixed yet: Truck length (15 min) assumed, two on one kernel | 0.5 | 1.0 |
| 50 re-evaluations | at most 52 s per file (5 files in 260 s, compilation included), one job | 0.7 | 0.8 |
| kernel setup and packing | 75 s per kernel, about 8 kernels | 0.2 | 0.2 |
| **sum** | | **14.1** | **25.5** |

* **Upper bound:** the smoke times scaled linearly to the full run, `10.17 x train_seconds + (wall - train_seconds)`. It also scales the one-time compilation, so it is too high. For block Z this gives 865, 1,039, 1,101,
  1,108 and 1,410 s per seed, 1.85 x the expected figure. The same factor is applied to W and the reruns (and doubled for the reproduction runs); their times were not measured here.
* **Result: 14.1 h expected, 25.5 h upper bound, 27.10 h left. Under the quota in both cases, so the README rule is not triggered:** neither W0 nor the E1 extension is dropped.
* The margin in the upper bound is 1.6 h. It does not cover a repeated kernel. Read the quota again before the last GPU kernels, and run block Z first.
