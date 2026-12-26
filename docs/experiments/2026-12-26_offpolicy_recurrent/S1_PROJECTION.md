# Stage 1: projection after the first kernel (TASK-047 s1a, 2026-12-26)

**The projection fits the quota: about 6.3 session hours still needed, 29.35 h left. No configuration is dropped, so there is no amendment.** No score was used for this.

## Measured (kernel `bfloat16/dpod-t047-s1a`, 2 x T4, commit `4904a976`)

Wall seconds per job as printed by the kernel's runner ([results/S1/logs/kernel_t047-s1a.log](results/S1/logs/kernel_t047-s1a.log)). Each run has 999,424 env steps.

| job | GPU | seconds |
|---|---|---|
| Q1 s7500 | 0 | 1,830 |
| Q1 s7501 | 1 | 1,770 |
| C0 s7500 | 1 | 427 |
| C0 s7501 | 0 | 425 |

* Mean: Q1 **1,800 s** (30 min), C0 **426 s**. Q1 is just under the smoke projection of 31-35 min.
* Jobs started about 65 s after the kernel and all had ended at 2,321 s. The queue before the start was about 4 min.
* All four result files pass `validate()`. No run failed.

## Projection

* U = 128: the measured 1,800 s.
* U = 32 and U = 8: 1,800 s times the smoke ratios, taken as the midpoints of the projected 1M times in [SMOKE.md](SMOKE.md) (33, 12, 7 min): **655 s** and **382 s**.
* Stage 2 and the final block use the most expensive level, U = 128.
* Two runs at a time. Setup is 90 s per kernel, for four more kernels (two stage 1, one stage 2, one final).

| block | runs | run seconds | session hours |
|---|---|---|---|
| rest of stage 1 | Q3, Q4 (4 x 1,800), Q2, Q6, Q7, Q8 (8 x 655), Q5 (2 x 382) | 13,204 | 1.83 |
| stage 2 | 4 RQ (1,800) + 4 C0 (426) | 8,904 | 1.24 |
| final block | 10 RQ + 10 C0 | 22,260 | 3.09 |
| setup | 4 kernels x 90 s | - | 0.10 |
| **to come** | | | **6.26** |
| already used (this kernel) | | | 0.65 |

## Quota read-out

`kaggle quota` (kaggle 2.2.6, command of `KAGGLE_COMPUTE.md`):

| read at (UTC) | GPU used | GPU remaining | total | refresh |
|---|---|---|---|---|
| 2026-12-26 00:02, before the push | 0.00 h | 30.00 h | 30.00 h | 2027-01-02 00:00 |
| 2026-12-26 00:46, after the kernel | 0.65 h | 29.35 h | 30.00 h | 2027-01-02 00:00 |

## Final list

Unchanged: **Q1, Q2, Q3, Q4, Q5, Q6, Q7, Q8** (README section 4), each on seeds 7500 and 7501, with C0 on the same seeds (run here).

| kernel job file | configurations, in run order | projected wall |
|---|---|---|
| `jobs/t047-s1a.json` (done) | Q1, C0 | 39 min (measured) |
| [jobs/t047-s1b.json](jobs/t047-s1b.json) | Q3, Q2, Q6, Q5 | 58 min |
| [jobs/t047-s1c.json](jobs/t047-s1c.json) | Q4, Q7, Q8 | 52 min |

Both seeds of a configuration are in the same kernel. The split is as equal as whole configurations allow.
