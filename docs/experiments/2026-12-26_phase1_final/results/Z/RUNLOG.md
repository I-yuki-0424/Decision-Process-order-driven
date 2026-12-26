# Block Z run log (TASK-20261226-048, b2)

No scores are read or interpreted here.

## Kernels (private, 2 x T4, one GPU slot, one after the other)

Both built from `f9158af4124f0a2bf83da9b14b5341353226b537` (clean, `origin/main`), job files `../../jobs/t048-z-a.json` and `t048-z-b.json`. Each pushed once.

| kernel | seeds | runs | pushed (JST) | first seen running | complete | queue | kernel wall |
|---|---|---|---|---|---|---|---|
| `bfloat16/dpod-t048-z-a` | 192-196 | 25 | 2026-12-26 20:55 | 23:40 | 2026-12-27 01:22 | 2 h 44 min | 1.72 h |
| `bfloat16/dpod-t048-z-b` | 197-201 | 25 | 2026-12-27 01:22 | 04:29 | 06:14 | 3 h 07 min | 1.74 h |

Start to end: 2026-12-26 20:55 to 2026-12-27 06:14 JST (9 h 18 min). GPU session hours of block Z: about 3.46 (kernel wall from the kernel logs).

Both kernels: image `kaggle-gpu-images/python@sha256:fc720c15...`, driver 580.178.04, jax 0.12.1, flax 0.12.12, optax 0.2.9, craftax 1.7.0, numpy 2.5.5, `XLA_FLAGS` empty (`logs/kernel_env_*.json`).

## Failures

None. No run was repeated, so there is no failure record.

## Checks after the fetch

50 of 50 result files and 50 of 50 parameter files. Every file: `git_dirty` false, commit as above, evaluator commit `733a08606a8ef8ecf46e9396a2222e13a5d423da`, role `final`, protocol `EP-A`, `gate_id` as registered
(Z0, Z4 none; Z1 G1.0; Z2 G1.1; Z3 G1.2), `env_steps_total` 999424, 256 evaluation episodes, train seed 192-201 with evaluation seed 574-583, `params_total` as registered, `scripts/result_schema.py` `validate` empty.
`sha256sum -c SHA256SUMS` passes.

Seeds 192-201 / 574-583 are now used.

## Quota (`kaggle quota`)

| when (JST) | used | left |
|---|---|---|
| 2026-12-26 20:55, before the first push | 2.90 h | 27.10 h |
| 2026-12-27 06:14, after block Z | 10.22 h | 19.78 h |

The difference (7.32 h) also holds kernels of the other tasks that used the second GPU slot. Next refresh 2027-01-02 09:00 JST.

## Files

* Results and logs: here, and byte-identical in `output/phase1/final_t048/Z/` (LFS).
* Parameters and `SHA256SUMS`: `output/phase1/final_t048/params/` (LFS, 197 MB); `SHA256SUMS` is also here.

## MLflow

Ingested on 2026-12-27 from the worktree into the store of the main checkout (`ingest --root output output/phase1/final_t048/Z`): 50 runs, 0 unregistered. The two "unsupported" files are `kernel_env_*.json`.
