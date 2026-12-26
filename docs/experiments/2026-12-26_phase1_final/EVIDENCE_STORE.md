# Evidence store (task a5, checked 2026-12-26)

Every result JSON of the sets below exists as an LFS object on the Hugging Face remote and as a plain copy under
`docs/experiments/` with the same SHA-256 as the LFS object id. No result file's bytes were changed.

Re-check the remote (pointers are read from git HEAD; exit 1 while the 32 lost logs of g12_t026 are listed):

```bash
python3 scripts/check_lfs_remote.py output/phase1/{g12_t026,push_t025,push_t026,truck_scale_t024/final,scaling_t028,dyna_t041,reuse_t043,rewmem_t044,predab_t046,rq_t047}
```

Result on 2026-12-26: 1515 pointers, 1483 objects present, 32 missing, **0 missing result JSON**.

## Result sets

`output/` = `output/phase1/`; plain copies = `docs/experiments/<experiment>/results/`. "Equal" counts result JSONs whose
plain copy hashes to the LFS oid.

| Set (`output/`) | Task | Plain copies (experiment, subdirectory) | JSON | Equal | Objects on remote (JSON + other) |
|---|---|---|---|---|---|
| `push_t025/finalA`, `B`, `C`, `H` | 025 | `2026-10-08_phase1_push`, same block names | 40 each | 40 each | all |
| `push_t025/finalD`, `E`, `F`, `G`, `I` | 025 | `2026-10-08_phase1_push`, same block names | 20 each | 20 each | all |
| `truck_scale_t024/final` | 024 | `2026-10-05_truck_scale_study`, `final/` | 80 | 80 | all (80 + 60 logs) |
| `g12_t026` | 026 | `2026-10-19_phase1_g12_tuning` | 32 | 32 | 38 of 70 (32 JSON + 6 driver logs) |
| `push_t026/finalJ`, `finalK`, `R2` | 027 | `2026-10-22_sample_efficiency` | 40, 10, 20 | 40, 10, 20 | all |
| `push_t026/R1`, `R3`-`R7` | 027 | `2026-10-22_sample_efficiency` | 152 | 152 | all |
| `scaling_t028/S` | 028 | `2026-10-25_data_scaling_reuse`, top level | 28 | 28 | all (28 + 28 logs) |
| `dyna_t041` | 041 | `2026-11-25_dyna_g12` | 37 | 37 | all |
| `reuse_t043` | 043 | `2026-12-22_reuse_equal_steps` | 8 | 8 | all |
| `rewmem_t044` | 044 | `2026-12-22_reward_memory` | 6 | 6 | all |
| `predab_t046` | 046 | `2026-12-23_predictor_ab_oracle_limits` | 48 | 48 | all |
| `rq_t047` | 047 | `2026-12-26_offpolicy_recurrent` | 18 | 18 | all |

Whole directories: `push_t025` 688 of 688 objects present, `push_t026` 444 of 444.

## What was added or repaired

- `g12_t026`: the 32 JSON objects were absent from the remote, as `COMPLIANCE_AUDIT.md` section 3 says. Their plain copies
  hash to the LFS oids; they were put into the local LFS store and uploaded. The 6 `*_driver.log` objects were in the
  local store with matching hashes and were uploaded too.
- `push_t026` and `scaling_t028`: not in git before (their commit `d1fac47` was reverted by `93c316c` because the upload
  failed then). The 500 untracked files of the main checkout all hash to the pointers of `d1fac47`; they are committed
  again and uploaded. Both paths are listed in that checkout's `.git/info/exclude`, so they were added with `git add -f`.
- Plain copies: 340 new files (`finalA`-`finalI`: 260, truck-scale `final`: 80).

## Lost

32 per-run log files of `g12_t026` (no result JSON): no object on the remote, none in the local LFS store, and no file
with a matching hash found on the VPS. Per directory and arm: `D2M` R0 2; `D3M` R0 2; `D4M` R0 2; `R1` R0 4, R1-R4 2 each,
R5 4, R6 2, R7 2; `R3` R8, R9, R10 2 each. `check_lfs_remote.py` lists their paths and oids. Other machines were not searched.

## Not covered

- TASK-020 finals (`output/phase1/final_1000k_t020`): cannot be quoted, so no copy was made.
- Screening directories of `push_t025` (`diag`, `K`, `Kkag`, `L`, `M`, `N`): objects present; no plain copies were added.
