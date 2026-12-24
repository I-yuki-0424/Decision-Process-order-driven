# Compute plan, E1-E5 (TASK-20261223-046)

**Lane for E2-E5, controls included: Kaggle** (chosen 2026-12-23 23:25 JST, before the first E2 result; binding for E3, E4 and E5). E1 runs on the PC.
**Changed 2026-12-24 (amendment in README.md):** the PC is set to `half`, so the E1 log runs, W0, W1 and W2 run on Kaggle T4; tree arms,
event report and unit tests stay on the PC CPU (at most 8 threads, about 17 GB RAM).

## Measured (first kernel `t046-e2a`, 2 x T4, one job per GPU, commit `e23d33fb`)

| item | value |
|---|---|
| `r2__s7400` (oracle h1, 2:1) | job 522 s; `wall_seconds` 518 s; `train_seconds` 447 s |
| `C0__s7400` | job 433 s; `wall_seconds` 430 s; `train_seconds` 349 s |
| setup before the jobs | 74 s |
| kernel session | about 600 s = 0.17 h |
| queue | 28 min (23:25 to 23:53 JST); not billed |

## Projection (2026-12-24 00:05 JST, from kernel `t046-e2a` alone; no reduction applies, so it did not change the other E2 runs)

GPU-hours = sum over runs of the time on one GPU. A Kaggle session holds two GPUs and two runs, so session hours are about half.
`r2` and C0 are measured; all other figures are estimates.

| part | lane | runs | per run | GPU-h | basis |
|---|---|---|---|---|---|
| E2 | Kaggle | 16 (4 each of C0, 1:1, 2:1, 4:1) | 430 / 480 / 520 / 620 s | 2.3 | C0, 2:1 measured; 1:1, 4:1 estimated |
| E3 (with 4:1) | Kaggle | 16 | 520-620 s + gate | 2.6-3.5 | upper figure allows 40 % for the gate |
| E4 | Kaggle | 12 | about 600 s | 2.0 | E3-like |
| E5 | Kaggle | 4 | about 900 s | 1.0 | TASK-041 `F_*` arms: 512-969 s on the PC |
| E1 logs, W0, W1, W2 | Kaggle T4 (amendment 2026-12-24) | 2 seeds | 4.5 + 10 + 25 + up to 210 min | 8.3 | task estimates, W2 at its maximum |
| **total** | | | | **about 17 (at most 18)** | |

**Below 30 GPU-hours: no reduction applies.** E5 stays, E4 keeps 4 seeds, E2 4:1 keeps 4 seeds, W1 stays, E3 is not reduced.

**Kaggle quota** (read 2026-12-23 23:22 JST, `KAGGLE_COMPUTE.md`): 30 h per week, 29.89 h left, refresh 2026-12-26 00:00 UTC. E2-E5 need about
4.5 session hours (8 to 9 GPU-hours at two runs per session) and fit within this week's quota.

## Measured after E2 (all 16 runs, 2026-12-24 01:12 JST)

| item | value |
|---|---|
| mean `wall_seconds`: C0 / 1:1 / 2:1 / 4:1 | 421 / 544 / 543 / 600 s |
| GPU time of E2 (sum of the 16 job times) | 8,495 s = 2.36 GPU-h (projected 2.3) |
| kernel sessions `t046-e2a` / `b` / `c` | 604 / 2,152 / 2,142 s = 1.36 h |
| queue | 28 to 32 min per push; not billed |
| Kaggle quota | 1.47 h used (smoke 0.11 included), **28.53 h left** of 30 h; refresh 2026-12-26 00:00 UTC |

The projection of about 17 GPU-hours (at most 18) stands, and no reduction applies. E3 runs at 2:1 and 4:1 (16 runs, `E2.md`): at the E2 times that is
2.6 GPU-h plus the cost of the gate.
