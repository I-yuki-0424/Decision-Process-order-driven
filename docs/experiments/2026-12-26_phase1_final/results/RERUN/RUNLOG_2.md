# Reruns, group 2: oracle Dyna, horizon-1 factorial, reward model with memory (TASK-20261226-048, b8)

* **Kernel:** `bfloat16/dpod-t048-r2` (private, 2 x T4), `jobs/t048-r2.json`, 18 runs.
* **Commit:** `20858fac5e4514d86fcdf891d17f65a3441d1309` (clean, on `origin/main`). Amendment 1 asks for one commit for `t048-r1` and `t048-r2`; `t048-r1` had not been pushed when this kernel was (status request: 403), so it has to be built from this commit.
* **Hours (2026-12-26 UTC):** pushed 18:07:48; queued about 2 h 40 min; kernel session about 1.6 h (last kernel log time 5,738 s); complete at the status check 4 h 17 min after the push.
* **Quota** (`kaggle quota`): 8.06 h used / 21.94 h left just before the push; 11.39 h used / 18.61 h left at 22:26 UTC (includes other kernels of this task). Refresh 2027-01-02 00:00 UTC.
* **Failures:** none. One attempt per run, no repeat, no setting changed.
* **Checks, all 18 files:** `git_dirty` false; `evaluator_commit` `733a0860`; `validate()` empty; `gate_eligible` false; role `tune`; `env_steps_total` 999,424; protocol `oracle-upper-bound` (O1, O2) or `oracle-diag-factorial` (F cells); `env_steps_auxiliary` 901,120 (O1, F cells) or 1,802,240 (O2) simulator steps. Parameter sums pass `sha256sum -c`.
* **These arms use the simulator: upper-bound controls, never gate evidence.**

Files: results and logs here and, byte-identical, in `output/phase1/final_t048/RERUN/` (LFS); parameters in `output/phase1/final_t048/params/` (LFS), sums there and in `params/SHA256SUMS`.
Not done: MLflow ingest (the store is in the main checkout).
