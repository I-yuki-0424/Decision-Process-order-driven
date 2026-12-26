# E1 extension: W0 and W2 on seeds 7402-7403 (TASK-20261226-048, b4)

* **Kernel:** `bfloat16/dpod-t048-e1w` (private, 2 x T4), `jobs/t048-e1w.json`, `--kernel-source bfloat16/dpod-t048-e1log`.
* **Commit:** `f9158af4124f0a2bf83da9b14b5341353226b537` (clean, on `origin/main`).
* **Hours (2026-12-26/27):** pushed 11:55 UTC; queued about 2 h 43 min; kernel session 3.44 h.
* **Quota rule:** not triggered (`SMOKE.md`), so neither W0 nor the extension was dropped. The quota was not re-read (CLI 1.7.4.5 has no `quota` command).
* **Failures:** none. One attempt per run, no repeat, no setting changed.
* **Checks:** four files, `git_dirty` false, `validate()` empty, headline over updates 172-244 (299,008 steps). W2 timing gate (0.4 s per model step): 0.294 s (7402), 0.349 s (7403).
* **`reward_pct` in these files is that of the logging policy, not of the predictor.**

| run | `success_accuracy` | `reward_mse_ratio` | `inv_intr_exact` | `success_recall` |
|---|---|---|---|---|
| W0 7402 | 0.708 | 0.517 | 0.644 | 0.554 |
| W0 7403 | 0.710 | 0.545 | 0.607 | 0.517 |
| W2 7402 | 0.995 | 0.245 | 0.893 | 0.992 |
| W2 7403 | 0.996 | 0.275 | 0.897 | 0.993 |

Files: results and logs here and in `output/phase1/final_t048/E1/` (LFS); parameters in `output/phase1/final_t048/E1/params/`, sums in `params/SHA256SUMS`.
Not done: MLflow ingest (the store is in the main checkout).
