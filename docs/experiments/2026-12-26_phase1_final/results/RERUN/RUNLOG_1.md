# Rerun group 1 run log (TASK-20261226-048, b7): control and learned one-step Dyna of TASK-041

No scores are read or interpreted here.

## Kernel (private, 2 x T4)

Built from `c8761cc014ed5dd623bbad0f7a041f6d1e249ee2` (clean, `origin/main`), job file `../../jobs/t048-r1.json` (20 runs). Pushed once.

| kernel | runs | pushed (JST) | first seen running | complete | queue | kernel wall |
|---|---|---|---|---|---|---|
| `bfloat16/dpod-t048-r1` | 20 | 2026-12-27 06:17 | 08:03 | 09:40 | 1 h 46 min | 1.59 h |

GPU session hours: about 1.6 (kernel wall from the kernel log). Image `kaggle-gpu-images/python@sha256:fc720c15...`, driver 580.178.04, jax 0.12.1, flax 0.12.12, optax 0.2.9, craftax 1.7.0, numpy 2.5.5, `XLA_FLAGS` empty
(`logs/kernel_env_t048-r1.json`).

## Failures

None. No run was repeated, so there is no failure record.

## Checks after the fetch

20 of 20 result files and 20 of 20 parameter files. Every file: `git_dirty` false, commit as above, evaluator commit `733a08606a8ef8ecf46e9396a2222e13a5d423da`, 999,424 steps, `scripts/result_schema.py` `validate` empty, `XLA_FLAGS` empty.
`role` (`tune`), `protocol` (`EP-A-tuning`), `gate_id` (none), `config`, `arm_kwargs`, `arm_key`, `params_total` and `params_deployed` equal those of the original file (`docs/experiments/2026-11-25_dyna_g12/results/S1` to `S4`).
All 20 parameter files pass `sha256sum -c`; the 16 of L1-L4 also hold the world model (C0 has none).

## Quota (`kaggle quota`)

| when (JST) | used | left |
|---|---|---|
| 2026-12-27 06:17, before the push | 10.27 h | 19.73 h |
| 2026-12-27 09:43, after the fetch | 12.99 h | 17.01 h |

The difference (2.72 h) also holds kernels of other tasks that used the second GPU slot. Next refresh 2027-01-02 09:00 JST.

## Files

* Results and logs: here, and byte-identical in `output/phase1/final_t048/RERUN/` (LFS).
* Parameters: `output/phase1/final_t048/params/` (LFS), with their lines added to its `SHA256SUMS`; the 20 lines of this group are also in `SHA256SUMS` here.
