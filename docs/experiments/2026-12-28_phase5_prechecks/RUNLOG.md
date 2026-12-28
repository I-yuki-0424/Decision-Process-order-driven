# t051: run log of the 40 pre-check runs

TASK-20261228-051. Times are JST. No score is read or interpreted here.

## Kernels

| kernel | jobs | finished (rc 0) | pushed | queued | kernel wall |
|---|---|---|---|---|---|
| `bfloat16/dpod-t051-a` (private, 2 x T4) | seeds 8000-8004 x P0, P1, P2, P4 | 20 / 20 | 2026-12-28 21:54 | about 1 h 45 min | 5,174 s (1.44 h) |
| `bfloat16/dpod-t051-b` (private, 2 x T4) | seeds 8005-8009 x P0, P1, P2, P4 | 20 / 20 | 2026-12-28 21:54 | about 1 h 45 min | 5,167 s (1.44 h) |

* Both built from commit `1d02ebe3e03ac743b4417dc6766707855a79396c` (= `origin/main` at build time). Version 1 of each; no second push.
* Both `wait` calls saw `complete` at 2026-12-29 01:05. `fetch` exit 0 for both (20 result files and 20 parameter files each).
* **Failures: none.** No crashed, skipped or repeated run, no `t051-c`, so no `--record-failure` entry. No seed added, replaced or dropped.

## Quota

| read | GPU used | left of 30 h |
|---|---|---|
| 2026-12-28 21:54, before the push | 13.53 h | 16.47 h |
| 2026-12-29 01:07, after both kernels | 16.41 h | 13.59 h |

2.88 h used (SMOKE.md projected 3.65). Refresh 2027-01-02 09:00.

## Files

* `results/`: 40 result JSONs; the same files in `output/phase5/prechecks_t051/` (LFS).
* `logs/`: 40 job logs, 2 kernel logs, 2 kernel environments.
* `results/params_SHA256SUMS`: 40 parameter files (about 200 MB). The files are not committed; they stay in the private output of the two kernels. Do not push a kernel of the same name: it replaces the output.
* Not ingested into MLflow by this task. Ingested at the close-out on 2026-12-29 from `output/phase5/prechecks_t051/` (experiment `phase-5`, 40 runs).

## Checks (all 40 files)

| check | result |
|---|---|
| `result_schema.validate()` missing fields | none |
| `env_steps_total` | 999,424 in all |
| `git_commit` | one: `1d02ebe3` |
| `code_sha256` | one: `31649f3db794...` |
| `phase` / `gate_id` / `gate_eligible` | 5 / null / false in all |
| evaluation episodes | 256 in all |
| seed in the file = seed in the name; 10 files per arm | yes |
