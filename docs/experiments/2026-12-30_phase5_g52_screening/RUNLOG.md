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

## 2026-12-30, second attempt: the 50 runs

This section replaces the state above. **All 50 runs finished. None is missing.** Times are JST. No score was read or interpreted; `report.py` output went to `/dev/null`.

Gate: [SMOKE2.md](SMOKE2.md) on `origin/main` says that P0, R2, L2, R4 and L4 pass.

### Kernels

| kernel | jobs | finished (rc 0) | pushed | queued | kernel wall (last log line) |
|---|---|---|---|---|---|
| `bfloat16/dpod-t052-a` (private, 2 x T4) | seeds 8100-8104 x P0, R2, L2, R4, L4 | 25 / 25 | 2026-12-30 19:01:23 | about 34 min | 7,043 s (1.96 h) |
| `bfloat16/dpod-t052-b` (private, 2 x T4) | seeds 8105-8109 x P0, R2, L2, R4, L4 | 25 / 25 | 2026-12-30 19:01:27 | about 34 min | 7,150 s (1.99 h) |

* Both built from commit `dccdb58360ff17663cfdc855d0cc6b277cc5d2f1` (= `origin/main` at build time, clean). Version 1 of each; no second push. They ran at the same time.
* First seen `running` at 19:35:35 (both); `wait` saw `complete` at 21:32:55 (a) and 21:34:58 (b). `fetch` exit 0 for both (25 result files and 25 parameter files each).
* **Failures: none.** No crashed, skipped or repeated run, so no `--record-failure` entry. No seed added, replaced or dropped.

### Quota

| read | GPU used | left of 30 h |
|---|---|---|
| 2026-12-30 19:01, before the push | 17.02 h | 12.98 h |
| 2026-12-30 21:35, after both kernels | 20.96 h | 9.04 h |

3.94 h used (SMOKE2.md projected 4.94). Refresh 2027-01-02 09:00.

### Files

* `results/`: 50 result JSONs; the same files in `output/phase5/g52_t052/` (LFS).
* `logs/`: 50 job logs, 2 kernel logs, 2 kernel environments, `params_SHA256SUMS`.
* `logs/params_SHA256SUMS`: 50 parameter files (about 260 MB; `sha256sum -c` passed on the fetched files). The files are not committed; they stay in the private output of the two kernels. Do not push a kernel of the same name: it replaces the output.
* Not ingested into MLflow by this task. Ingested at the close-out on 2026-12-30 (experiment `phase-5`, 50 runs).

### Checks (all 50 files)

| check | result |
|---|---|
| `result_schema.validate()` missing fields | none |
| `env_steps_total` | 999,424 in all |
| `git_commit` | one: `dccdb583` |
| `code_sha256` | one: `4f4ba540f4bd...` |
| `phase` / `gate_id` / `gate_eligible` | 5 / null / false in all |
| protocol | `diag-phase5-g52-screening` in all |
| evaluation episodes | 256 in all |
| seed in the file = seed in the name; evaluation seed = seed + 382 | yes |
| `eval_accept0.commit_f` | 0 in all 40 files of R2, L2, R4, L4 (P0 has no check) |
| files per arm | 10 each |
| `python3 report.py > /dev/null` | exit 0 |
