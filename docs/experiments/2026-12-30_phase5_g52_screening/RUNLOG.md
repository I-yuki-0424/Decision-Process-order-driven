# Run log: the 50 G5.2 screening runs (TASK-20261230-052)

**State, 2026-12-30: none of the 50 runs was started. All 50 are missing.** No kernel was built or pushed for them, and no quota was used.

## Why

* [SMOKE.md](SMOKE.md): P0, R2, L2 and R4 pass; **L4 fails** the training-f rule of README section 10 (`train_thr_f` 0.466, 0.054 below the target 0.52, limit 0.05).
* [README.md](README.md) amendment 1: none of the 50 runs may be pushed until a further amendment gives a new threshold rule. No such amendment exists at `0f7f236` (`origin/main` when checked).
* No arm is marked as stopped, and no amendment allows leaving L4 out. So the other four arms were not run on their own either.

## Missing runs

| kernel | job file | seeds | arms | runs | status |
|---|---|---|---|---|---|
| `t052-a` | `jobs/t052-a.json` | 8100-8104 | P0, R2, L2, R4, L4 | 25 | not pushed |
| `t052-b` | `jobs/t052-b.json` | 8105-8109 | P0, R2, L2, R4, L4 | 25 | not pushed |

No seed was added, replaced or dropped. `results/` holds only the smoke files, and `output/phase5/g52_t052/` does not exist.

## Kernels, commit, times, queue, failures, checks

| item | value |
|---|---|
| kernels, run commit, times, queue | none |
| quota | not read again (no push). Last reading, in SMOKE.md: 13.40 h of 30 h left, 2026-12-30 14:15 JST; refresh 2027-01-02 09:00 JST |
| failed runs, MLflow failure records | none |
| check table | no result file to check |

## Needed before the runs (README section 10, SMOKE.md)

1. A dated amendment with a new threshold rule.
2. The code change and its review.
3. The smoke again on seed 8091, all checks passing, and a new time projection (`sec` in the job files).
4. Then this task: both kernels from one clean commit on `origin/main`.
