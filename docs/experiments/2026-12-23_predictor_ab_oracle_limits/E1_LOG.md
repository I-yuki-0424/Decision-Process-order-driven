# E1: transition logs (TASK-20261223-046, t2)

Diagnostics on tuning seeds 7400-7401 (role `diag`, protocol `diag-translog`, not gate eligible). No predictor arm has been scored.

## Runs

Kaggle kernel `bfloat16/dpod-t046-e1log` (private), 2 x T4, one seed per GPU, commit `bf9165d1`, one push, both finished.
999,424 env steps per seed, 256 evaluation episodes. Files: `results/E1/`.

| seed | reward_pct | score_pct | C0 of the same seed (E2) | difference reward_pct / score_pct | sha256 of `manifest.json` |
|---|---|---|---|---|---|
| 7400 | 48.70 | 20.36 | 48.70 / 20.36 | 0.00 / 0.00 (identical values) | `9d69b0c41f22ca1474e347dad45735a473d7dfc1ca9cd013e2246da17f55a196` |
| 7401 | 48.69 | 19.01 | 48.21 / 18.29 | +0.48 / +0.72 | `8cd958f186b9fbcfc82ffec0bf6816cb5a612cb4b5f02a9f07cb9efe72427774` |

The C0 runs of E2 and the log runs are both from Kaggle T4, so the difference shows how far the same seed repeats on one lane, not whether Kaggle and the PC agree
(wording corrected by the audit, 2026-12-25). No pass line.

## Logs

* PC: `/root/dpod/out/t046/translog/s7400` and `/root/dpod/out/t046/translog/s7401` (about 279 MB each, not committed).
  All 14 arrays of each seed were checked on the PC against the manifest (`TransLog(path, verify=True)`); 999,424
  transitions each. The copy on the VPS was deleted.
* Kaggle: the kernel output, `translog_s<seed>.tar` (how to attach it: `../2026-12-22_phase1_recovery/KAGGLE_COMPUTE.md`;
  the mount has not been exercised yet).
* Size is about 279 bytes per transition (`obs` and `nobs` are both stored), not the 150 of the task estimate.
* The T4 gave the same count -> float32 table as the PC CPU (7 -> 0.69970703).

## Checks

* `tests.test_epa_translog` on the PC, `--cpu 2`, code `c68699d`: `Ran 6 tests in 94.448s`, `OK`.
  The first run (code `51164d7`) failed: after the merge of main, `DynaTrainer._rollout` reads `im_gate`, which the log
  trainer did not set. Fixed before the log runs.
* `dpod_pc.sh run` under `half`: `--gpu` refused (rc 2, message points to the README amendment), `--cpu 1 -- true` accepted (rc 0).
* `scripts/result_schema.py` `validate`: no errors for either result file.
