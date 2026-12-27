# MLflow store: state on 2026-12-22

**Update 2026-12-27:** TASK-20261226-048 added 102 finished runs (`phase1/final_t048`: `Z` 50, `E1` 14, `RERUN` 38), ingested from `output/` with `--root output`. Active runs now: 1799 (`phase-1` 1763: 1750
finished, 11 failed, 2 killed; `side-botsystem` 36). UNREGISTERED rows: 0. The smoke and reproduction runs are not ingested.

**Update 2026-12-26:** TASK-20261226-047 added 18 finished runs (`phase1/rq_t047`). Active runs now: 1697 (`phase-1` 1661: 1648 finished, 11 failed, 2 killed; `side-botsystem` 36). Six entries of the same files,
ingested earlier without `--root output`, were soft-deleted. Always ingest from `output/` with `--root output`: another root gives other source keys, so the duplicate check does not see them.

**Update 2026-12-25:** TASK-20261223-046 added 48 finished runs (`phase1/predab_t046`) and 2 failure records. Active runs now: 1679 (`phase-1` 1643: 1630
finished, 11 failed, 2 killed; `side-botsystem` 36). The numbers below are the state of 2026-12-22.

Store: `/mnt/data/projects/Decision-Process-order-driven/mlflow_local/mlflow.db` (gitignored; it exists only in the main checkout).
The store indexes result files; the files under `output/` stay the source of truth. It was added to, not rebuilt.

```bash
bash scripts/mlflow_env.sh report summary                                             # also: top, ach, arch NAME, size
bash scripts/mlflow_env.sh ingest --root output output/phase1 output/failures         # idempotent
bash scripts/mlflow_env.sh test tests.test_mlflow_ingest
```

Never `rm -rf mlflow_local`: the side-botsystem runs cannot all be rebuilt from files.
A backup of the db from before this work is in `mlflow_local/backup-20261222/`.

## Result

* Active runs 315 -> 1629. `phase-1`: 293 -> 1593 (1582 finished, 10 failed, 1 killed). `side-botsystem`: 22 -> 36 (all killed).
* No run is `RUNNING`. **UNREGISTERED phase-1 rows: 0.** No duplicate source key.
* The 315 runs that were active before keep their status, model id and source key.
* `push_t025` is present (332 runs). Its G1.1 block I (`finalI`, GRU-TP, 10 seeds) averages 48.72 / 18.82, as in the result files.
  The `dirs` column of `summary` shows only the last path part (`finalA` ... `finalI`, `K`, `M`), not the name `push_t025`.

## Runs per source directory

| source directory | before | after |
|---|---:|---:|
| (side-botsystem, exchange/*) | 22 | 36 |
| failures | 6 | 11 |
| phase1/dyna_t041 | 37 | 37 |
| phase1/final_1000k | 0 | 60 |
| phase1/final_1000k_all | 0 | 60 |
| phase1/final_1000k_t020 | 0 | 30 |
| phase1/final_100k | 0 | 60 |
| phase1/final_100k_all | 0 | 60 |
| phase1/g12_t026 | 0 | 32 |
| phase1/push_t025 | 0 | 332 |
| phase1/push_t026 | 222 | 222 |
| phase1/recipe_t023 | 0 | 68 |
| phase1/reference | 0 | 10 |
| phase1/reuse_t043 | 0 | 8 |
| phase1/rewmem_t044 | 0 | 6 |
| phase1/scaling_t028 | 28 | 28 |
| phase1/truck_scale_t024 | 0 | 275 |
| phase1/tune_1000k | 0 | 24 |
| phase1/tune_1000k_gru_tune | 0 | 10 |
| phase1/tune_1000k_lr3e-3 | 0 | 12 |
| phase1/tune_1000k_t020 | 0 | 98 |
| phase1/tune_100k | 0 | 108 |
| phase1/tune_100k_explore | 0 | 24 |
| phase1/tune_100k_lr1e-4 | 0 | 18 |
| total active runs | 315 | 1629 |

## Side-botsystem runs: a defect in the ingest had deleted 14 of them

`mlflow_ingest.py` treated every `RUNNING` run with a source key as the leftover of an interrupted ingest and soft-deleted it.
The store shows 14 side-botsystem runs deleted this way at 2026-11-24 20:51 UTC (the time of the TASK-041 ingest), with no other
active run for the same key. The script now replaces only `RUNNING` runs whose source key it is ingesting.

The store held 18 `RUNNING` rows, all soft-deleted (that defect and re-runs of `mlflow_ingest_botsystem.py`); the newest started
2026-11-05. All 18 are now `KILLED`, with tag `end_reason=interrupted` and the note `stale RUNNING closed 2026-12-22`:

* 14 had no other active run for their key: **restored** (active again).
* 4 (`train3` x3, `train5`) are older snapshots of an execution that has an active run: closed and left deleted.

The earlier count "58 side-botsystem runs, 40 killed, 18 running" included soft-deleted rows.

## `g12_t026`: ingested from verified copies; the LFS objects are still missing

The 70 LFS objects of `output/phase1/g12_t026` return 404 on both the Hugging Face and the GitHub LFS endpoints.
38 of them (all 32 result JSONs and 6 driver logs) have copies in `docs/experiments/2026-10-19_phase1_g12_tuning/results/` whose
SHA-256 equals the LFS object id. Those copies were placed over the pointers in the working tree (no change to git) and ingested.
A fresh checkout will again see pointers until the objects are uploaded (COMPLIANCE_AUDIT.md, defect 9). The other 32 logs have
no verified copy.

## Files the ingest could not read

No LFS pointer and no unreadable file was left. 13 JSON files are not result files (tuning selection tables and death
diagnostics), so they make no run:

* `output/phase1/push_t025/diag/E1_deaths.json`
* `output/phase1/push_t025/diag/G4TP1_deaths.json`
* `output/phase1/push_t025/diag/G4_deaths.json`
* `output/phase1/push_t025/diag/TP1_deaths.json`
* `output/phase1/recipe_t023/arch/arch_selection.json`
* `output/phase1/recipe_t023/tune/recipe_selection.json`
* `output/phase1/tune_1000k/selection.json`
* `output/phase1/tune_1000k_derived/selection.json`
* `output/phase1/tune_1000k_lr3e-3/selection.json`
* `output/phase1/tune_1000k_t020/selection.json`
* `output/phase1/tune_100k/selection.json`
* `output/phase1/tune_100k_explore/selection.json`
* `output/phase1/tune_100k_lr1e-4/selection.json`

## New result files under `output/`

`phase1/dyna_t041/` (37; same keys as the runs already stored), `phase1/reuse_t043/` (8), `phase1/rewmem_t044/` (6) and
`failures/` (6 dyna records) are copies of the files under `docs/experiments/`. They are committed, and their 57 LFS objects were
accepted by the remote. The main checkout already holds untracked copies of `output/phase1/dyna_t041/` and of the six dyna failure
records; git will refuse to update that checkout over them until they are moved away (compare them first).

## `report summary`

### phase-1  (mean ± SE over n seeds; reward_pct = % of 22 achievements, score_pct = Crafter score; only protocol EP-A gates a phase, others are screening)

| model_id | arm | protocol | role | lr | n | env_steps | params_total | reward_pct | score_pct | oracle_ctl | dirs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Base_O02_D06_S00 | gru256+ln+skip+tp1+lp1k3 | EP-A | final | 0.001 | 10 | 999,424 | 1,521,622 | 49.61 ± 0.55 | 19.88 ± 0.41 | false | finalJ |
| Idea4_O01_D05_S04 | tfgru64x2w128+mem+pa+hs+tp1h | EP-A | final | 0.001 | 50 | 999,424 | 484,117 | 49.36 ± 0.55 | 18.64 ± 0.52 | false | finalC,finalF,finalG… |
| Base_O02_D04_S00 | gru256+ln+skip+tp1 | EP-A | final | 0.001 | 80 | 999,424 | 1,254,358 | 48.57 ± 0.14 | 18.58 ± 0.19 | false | finalA,finalB,finalC… |
| Idea4_O01_D04_S00 | tfgru64x2w128+mem+pa+hs | EP-A | final | 0.001 | 80 | 999,424 | 283,603 | 47.21 ± 0.41 | 17.22 ± 0.35 | false | final,finalA,finalB… |
| Idea4_O01_D04_S02 | tfgru128x2w256+mem+pa+hs | EP-A | final | 0.001 | 10 | 999,424 | 927,635 | 47.15 ± 1.19 | 17.46 ± 1.12 | false | final |
| Idea4_O01_D01_S06 | tfgru64x2w256+mem+pa+hs | EP-A | final | 0.001 | 10 | 999,424 | 467,155 | 46.17 ± 0.95 | 16.87 ± 0.90 | false | final |
| Idea4_O01_D04_S09 | tfgru64x2w128+mem+pa+hs-nocand | EP-A | final | 0.001 | 10 | 999,424 | 282,450 | 45.70 ± 1.45 | 15.88 ± 1.16 | false | final |
| Idea4_O01_D05_S00 | tfgru64x2w128+mem+pa+hs+tp1 | EP-A | final | 0.001 | 20 | 999,424 | 371,093 | 45.47 ± 0.97 | 15.59 ± 0.73 | false | finalA,finalB |
| Base_O02_D02_S00 | gru256+ln+skip | EP-A | final | 0.001 | 80 | 999,424 | 1,012,884 | 45.31 ± 0.17 | 15.50 ± 0.15 | false | final,finalA,finalB… |
| Idea4_O01_D04_S13 | tfgru64x2w128 | EP-A | final | 0.001 | 10 | 999,424 | 272,723 | 44.26 ± 1.06 | 13.76 ± 0.51 | false | final |
| Base_O02_D03_S02 | gru512 | EP-A | final | 0.00045 | 10 | 999,936 | 2,799,634 | 41.56 ± 0.28 | 13.59 ± 0.17 | false | final |
| Idea4_O01_D01_S06 | tfgru64x2w256+mem+pa+hs | EP-A | final | 0.0014954284394328645 | 10 | 999,424 | 467,155 | 39.29 ± 2.17 | 11.08 ± 1.25 | false | final |
| Base_O02_D01_S00 | cnngru32-64w256 | EP-A | final | 0.001 | 10 | 999,424 | 1,593,618 | 34.64 ± 0.49 | 9.30 ± 0.36 | false | final_1000k_t020 |
| Idea4_O01_D01_S00 | tfgru64x2w256 | EP-A | final | 0.001421148106976322 | 10 | 999,424 | 447,827 | 34.19 ± 1.62 | 9.19 ± 0.74 | false | final_1000k_t020 |
| Base_O02_D00_S00 | gru256 | EP-A | final | 0.001 | 10 | 999,424 | 875,538 | 33.57 ± 0.83 | 9.12 ± 0.48 | false | final_1000k,final_1000k_all |
| Base_O02_D00_S00 | gru256 | EP-A | final | 0.001421148106976322 | 10 | 999,424 | 875,538 | 32.45 ± 0.70 | 8.16 ± 0.37 | false | final_1000k_t020 |
| Base_O01_D00_S00 | mlp512x3 | EP-A | final | 0.001 | 10 | 999,424 | 2,438,162 | 30.14 ± 0.46 | 7.08 ± 0.36 | false | final_1000k,final_1000k_all |
| Idea4_O01_D00_S00 | tf64x2h4 | EP-A | final | 0.001 | 10 | 999,424 | 196,162 | 29.24 ± 0.36 | 6.67 ± 0.31 | false | final_1000k,final_1000k_all |
| Idea6_O01_D00_S00 | tf64x2h4+wm_trained | EP-A | final | 0.003 | 10 | 999,424 | 977,700 | 28.58 ± 0.75 | 6.71 ± 0.47 | false | final_1000k,final_1000k_all |
| Idea6_O01_D00_S01 | tf64x2h4+wm_random | EP-A | final | 0.001 | 10 | 999,424 | 977,700 | 27.16 ± 0.93 | 5.86 ± 0.51 | false | final_1000k,final_1000k_all |
| Chunk_O01_D00_S00 | chunkppo_k1_h4 | EP-A | final | 0.0003 | 10 | 999,424 | 1,409,235 | 23.90 ± 0.34 | 4.58 ± 0.12 | false | final_1000k,final_1000k_all |
| Base_O02_D07_S02 | gru512+ln+skip+tp1+rs0 | EP-A-P5-contested-reward-coefficient | final | 0.001 | 20 | 999,424 | 3,640,790 | 52.66 ± 0.39 | 21.09 ± 0.49 | false | finalJ,finalK |
| Base_O02_D07_S01 | gru256+ln+skip+tp1+lp1k3+rs0 | EP-A-P5-contested-reward-coefficient | final | 0.001 | 10 | 999,424 | 1,521,622 | 50.35 ± 0.84 | 20.28 ± 0.65 | false | finalJ |
| Base_O01_D00_S00 | mlp512x3 | EP-A-mini | final | 0.001 | 10 | 98,304 | 2,438,162 | 20.10 ± 0.16 | 3.71 ± 0.09 | false | final_100k,final_100k_all |
| Base_O02_D00_S00 | gru256 | EP-A-mini | final | 0.003 | 10 | 98,304 | 875,538 | 20.06 ± 0.28 | 3.16 ± 0.10 | false | final_100k,final_100k_all |
| Chunk_O01_D00_S00 | chunkppo_k1_h4 | EP-A-mini | final | 0.0003 | 10 | 99,840 | 1,409,235 | 18.60 ± 0.33 | 3.03 ± 0.12 | false | final_100k,final_100k_all |
| Idea4_O01_D00_S00 | tf64x2h4 | EP-A-mini | final | 0.0003 | 10 | 98,304 | 196,162 | 18.17 ± 0.28 | 3.31 ± 0.07 | false | final_100k,final_100k_all |
| Idea6_O01_D00_S01 | tf64x2h4+wm_random | EP-A-mini | final | 0.0003 | 10 | 99,840 | 977,700 | 17.69 ± 0.31 | 2.92 ± 0.08 | false | final_100k,final_100k_all |
| Idea6_O01_D00_S00 | tf64x2h4+wm_trained | EP-A-mini | final | 0.0003 | 10 | 98,304 | 977,700 | 17.64 ± 0.18 | 3.07 ± 0.06 | false | final_100k,final_100k_all |
| Base_O02_D04_S00 | gru256+ln+skip+tp1 | EP-A-mini | tune | 0.001 | 4 | 499,712 | 1,254,358 | 35.42 ± 1.14 | 10.36 ± 0.43 | false | S |
| Base_O01_D00_S00 | mlp512x3 | EP-A-mini | tune | 0.001 | 3 | 98,304 | 2,438,162 | 20.68 ± 0.28 | 3.68 ± 0.03 | false | tune_100k |
| Base_O02_D00_S00 | gru256 | EP-A-mini | tune | 0.003 | 3 | 98,304 | 875,538 | 20.64 ± 0.12 | 3.40 ± 0.03 | false | tune_100k |
| Base_O02_D00_S00 | gru256 | EP-A-mini | tune | 0.001 | 3 | 98,304 | 875,538 | 20.18 ± 0.30 | 3.38 ± 0.16 | false | tune_100k |
| Base_O01_D00_S00 | mlp512x3 | EP-A-mini | tune | 0.003 | 3 | 98,304 | 2,438,162 | 20.05 ± 0.53 | 3.41 ± 0.16 | false | tune_100k |
| Base_O02_D00_S00 | gru256 | EP-A-mini | tune | 0.001 | 3 | 99,840 | 875,538 | 19.61 ± 0.14 | 3.05 ± 0.23 | false | tune_100k |
| Chunk_O01_D00_S00 | chunkppo_k1_h4 | EP-A-mini | tune | 0.0003 | 3 | 99,840 | 1,409,235 | 19.42 ± 0.32 | 3.26 ± 0.11 | false | tune_100k |
| Chunk_O01_D00_S00 | chunkppo_k1_h4 | EP-A-mini | tune | 0.001 | 3 | 98,304 | 1,409,235 | 19.36 ± 0.51 | 3.38 ± 0.15 | false | tune_100k |
| Base_O01_D00_S00 | mlp512x3 | EP-A-mini | tune | 0.0003 | 3 | 98,304 | 2,438,162 | 19.21 ± 0.26 | 3.47 ± 0.14 | false | tune_100k |
| Idea4_O01_D03_S00 | tf128x3h4 | EP-A-mini | tune | 0.0003 | 3 | 98,304 | 787,202 | 19.19 ± 0.10 | 3.44 ± 0.11 | false | tune_100k_explore |
| Base_O02_D00_S00 | gru256 | EP-A-mini | tune | 0.0003 | 3 | 99,840 | 875,538 | 19.05 ± 0.45 | 2.82 ± 0.16 | false | tune_100k |
| Base_O01_D00_S00 | mlp512x3 | EP-A-mini | tune | 0.0003 | 3 | 99,840 | 2,438,162 | 18.98 ± 0.51 | 3.04 ± 0.18 | false | tune_100k |
| Idea4_O01_D00_S00 | tf64x2h4 | EP-A-mini | tune | 0.0003 | 3 | 98,304 | 196,162 | 18.93 ± 0.60 | 3.34 ± 0.24 | false | tune_100k |
| Idea6_O01_D01_S01 | tf64x2h4+wm_random+sc+q | EP-A-mini | tune | 0.001 | 3 | 98,304 | 2,192,676 | 18.73 ± 0.17 | 3.22 ± 0.05 | false | tune_100k_explore |
| Idea4_O01_D02_S00 | tf64x2h0 | EP-A-mini | tune | 0.001 | 3 | 98,304 | 195,970 | 18.73 ± 0.47 | 3.13 ± 0.05 | false | tune_100k_explore |
| Chunk_O01_D00_S00 | chunkppo_k1_h4 | EP-A-mini | tune | 0.001 | 3 | 99,840 | 1,409,235 | 18.72 ± 0.27 | 3.07 ± 0.08 | false | tune_100k |
| Idea4_O01_D03_S00 | tf128x3h4 | EP-A-mini | tune | 0.001 | 3 | 98,304 | 787,202 | 18.69 ± 0.55 | 3.51 ± 0.41 | false | tune_100k_explore |
| Idea4_O01_D02_S00 | tf64x2h0 | EP-A-mini | tune | 0.0003 | 3 | 98,304 | 195,970 | 18.60 ± 0.08 | 3.28 ± 0.11 | false | tune_100k_explore |
| Chunk_O01_D00_S00 | chunkppo_k1_h4 | EP-A-mini | tune | 0.003 | 3 | 98,304 | 1,409,235 | 18.47 ± 0.40 | 3.25 ± 0.18 | false | tune_100k |
| Idea4_O01_D00_S00 | tf64x2h4 | EP-A-mini | tune | 0.001 | 3 | 98,304 | 196,162 | 18.47 ± 0.42 | 3.30 ± 0.22 | false | tune_100k |
| Base_O01_D00_S00 | mlp512x3 | EP-A-mini | tune | 0.001 | 3 | 99,840 | 2,438,162 | 18.42 ± 0.47 | 2.90 ± 0.07 | false | tune_100k |
| Idea6_O01_D00_S00 | tf64x2h4+wm_trained | EP-A-mini | tune | 0.0003 | 3 | 98,304 | 977,700 | 18.17 ± 0.34 | 3.34 ± 0.08 | false | tune_100k |
| Idea6_O01_D01_S00 | tf64x2h4+wm_trained+sc+q | EP-A-mini | tune | 0.001 | 3 | 98,304 | 2,192,676 | 18.10 ± 0.30 | 3.03 ± 0.03 | false | tune_100k_explore |
| Idea6_O01_D00_S01 | tf64x2h4+wm_random | EP-A-mini | tune | 0.0003 | 3 | 99,840 | 977,700 | 18.08 ± 0.28 | 2.87 ± 0.22 | false | tune_100k |
| Idea6_O01_D00_S01 | tf64x2h4+wm_random | EP-A-mini | tune | 0.001 | 3 | 98,304 | 977,700 | 18.08 ± 0.10 | 3.18 ± 0.18 | false | tune_100k |
| Idea4_O01_D00_S00 | tf64x2h4 | EP-A-mini | tune | 0.001 | 3 | 99,840 | 196,162 | 18.07 ± 0.18 | 2.70 ± 0.03 | false | tune_100k |
| Idea4_O01_D00_S00 | tf64x2h4 | EP-A-mini | tune | 0.003 | 3 | 98,304 | 196,162 | 18.06 ± 0.06 | 3.13 ± 0.21 | false | tune_100k |
| Idea6_O01_D01_S01 | tf64x2h4+wm_random+sc+q | EP-A-mini | tune | 0.0003 | 3 | 98,304 | 2,192,676 | 18.05 ± 0.17 | 3.13 ± 0.10 | false | tune_100k_explore |
| Base_O01_D00_S00 | mlp512x3 | EP-A-mini | tune | 0.0001 | 3 | 98,304 | 2,438,162 | 18.00 ± 0.21 | 3.16 ± 0.17 | false | tune_100k_lr1e-4 |
| Idea6_O01_D01_S00 | tf64x2h4+wm_trained+sc+q | EP-A-mini | tune | 0.0003 | 3 | 98,304 | 2,192,676 | 18.00 ± 0.14 | 3.19 ± 0.16 | false | tune_100k_explore |
| Idea6_O01_D00_S01 | tf64x2h4+wm_random | EP-A-mini | tune | 0.003 | 3 | 98,304 | 977,700 | 18.00 ± 0.20 | 3.15 ± 0.18 | false | tune_100k |
| Idea4_O01_D00_S00 | tf64x2h4 | EP-A-mini | tune | 0.0003 | 3 | 99,840 | 196,162 | 17.90 ± 0.64 | 2.83 ± 0.09 | false | tune_100k |
| Idea6_O01_D00_S00 | tf64x2h4+wm_trained | EP-A-mini | tune | 0.001 | 3 | 99,840 | 977,700 | 17.89 ± 0.43 | 2.71 ± 0.03 | false | tune_100k |
| Idea6_O01_D00_S01 | tf64x2h4+wm_random | EP-A-mini | tune | 0.0003 | 3 | 98,304 | 977,700 | 17.79 ± 0.20 | 3.18 ± 0.03 | false | tune_100k |
| Base_O02_D00_S00 | gru256 | EP-A-mini | tune | 0.003 | 3 | 99,840 | 875,538 | 17.79 ± 0.55 | 2.74 ± 0.12 | false | tune_100k |
| Idea6_O01_D00_S00 | tf64x2h4+wm_trained | EP-A-mini | tune | 0.003 | 3 | 99,840 | 977,700 | 17.76 ± 0.36 | 2.76 ± 0.23 | false | tune_100k |
| Base_O02_D00_S00 | gru256 | EP-A-mini | tune | 0.0003 | 3 | 98,304 | 875,538 | 17.76 ± 0.28 | 2.88 ± 0.09 | false | tune_100k |
| Idea6_O01_D00_S00 | tf64x2h4+wm_trained | EP-A-mini | tune | 0.003 | 3 | 98,304 | 977,700 | 17.73 ± 0.50 | 2.87 ± 0.15 | false | tune_100k |
| Chunk_O01_D00_S00 | chunkppo_k1_h4 | EP-A-mini | tune | 0.0003 | 3 | 98,304 | 1,409,235 | 17.68 ± 0.17 | 3.10 ± 0.03 | false | tune_100k |
| Base_O02_D00_S00 | gru256 | EP-A-mini | tune | 0.0001 | 3 | 98,304 | 875,538 | 17.68 ± 0.23 | 2.93 ± 0.17 | false | tune_100k_lr1e-4 |
| Idea6_O01_D00_S00 | tf64x2h4+wm_trained | EP-A-mini | tune | 0.001 | 3 | 98,304 | 977,700 | 17.55 ± 0.37 | 3.11 ± 0.20 | false | tune_100k |
| Chunk_O01_D00_S00 | chunkppo_k1_h4 | EP-A-mini | tune | 0.003 | 3 | 99,840 | 1,409,235 | 17.52 ± 0.29 | 2.67 ± 0.19 | false | tune_100k |
| Idea6_O01_D00_S01 | tf64x2h4+wm_random | EP-A-mini | tune | 0.0001 | 3 | 98,304 | 977,700 | 17.31 ± 0.12 | 2.99 ± 0.18 | false | tune_100k_lr1e-4 |
| Idea6_O01_D00_S00 | tf64x2h4+wm_trained | EP-A-mini | tune | 0.0003 | 3 | 99,840 | 977,700 | 17.25 ± 0.68 | 2.81 ± 0.04 | false | tune_100k |
| Idea6_O01_D00_S00 | tf64x2h4+wm_trained | EP-A-mini | tune | 0.0001 | 3 | 98,304 | 977,700 | 17.24 ± 0.04 | 3.06 ± 0.05 | false | tune_100k_lr1e-4 |
| Idea4_O01_D00_S00 | tf64x2h4 | EP-A-mini | tune | 0.0001 | 3 | 98,304 | 196,162 | 17.18 ± 0.14 | 3.01 ± 0.07 | false | tune_100k_lr1e-4 |
| Idea4_O01_D00_S00 | tf64x2h4 | EP-A-mini | tune | 0.003 | 3 | 99,840 | 196,162 | 16.89 ± 0.72 | 2.42 ± 0.13 | false | tune_100k |
| Idea6_O01_D00_S01 | tf64x2h4+wm_random | EP-A-mini | tune | 0.001 | 3 | 99,840 | 977,700 | 16.51 ± 0.59 | 2.30 ± 0.37 | false | tune_100k |
| Idea6_O01_D00_S01 | tf64x2h4+wm_random | EP-A-mini | tune | 0.003 | 3 | 99,840 | 977,700 | 16.19 ± 0.36 | 2.47 ± 0.10 | false | tune_100k |
| Chunk_O01_D00_S00 | chunkppo_k1_h4 | EP-A-mini | tune | 0.0001 | 3 | 98,304 | 1,409,235 | 15.76 ± 0.28 | 2.80 ± 0.06 | false | tune_100k_lr1e-4 |
| Base_O01_D00_S00 | mlp512x3 | EP-A-mini | tune | 0.003 | 3 | 99,840 | 2,438,162 | 11.36 ± 1.94 | 1.21 ± 0.19 | false | tune_100k |
| Base_O02_D00_S00 | gru256 | EP-A-partial | tune | 0.001 | 12 | 999,424 | 875,538 | 31.25 ± 0.74 | 8.27 ± 0.43 | false | tune_1000k,tune_1000k_gru_tune |
| Base_O01_D00_S00 | mlp512x3 | EP-A-partial | tune | 0.001 | 2 | 999,424 | 2,438,162 | 29.46 ± 0.37 | 6.87 ± 0.28 | false | tune_1000k |
| Idea4_O01_D00_S00 | tf64x2h4 | EP-A-partial | tune | 0.001 | 2 | 999,424 | 196,162 | 29.22 ± 2.51 | 6.44 ± 0.98 | false | tune_1000k |
| Idea6_O01_D00_S00 | tf64x2h4+wm_trained | EP-A-partial | tune | 0.003 | 2 | 999,424 | 977,700 | 28.91 ± 1.94 | 6.98 ± 1.77 | false | tune_1000k_lr3e-3 |
| Base_O02_D00_S00 | gru256 | EP-A-partial | tune | 0.003 | 2 | 999,424 | 875,538 | 28.31 ± 0.95 | 6.61 ± 0.26 | false | tune_1000k_lr3e-3 |
| Base_O01_D00_S00 | mlp512x3 | EP-A-partial | tune | 0.0003 | 2 | 999,424 | 2,438,162 | 28.27 ± 0.12 | 6.72 ± 0.06 | false | tune_1000k |
| Base_O02_D00_S00 | gru256 | EP-A-partial | tune | 0.0003 | 2 | 999,424 | 875,538 | 27.02 ± 0.40 | 6.67 ± 0.30 | false | tune_1000k |
| Idea6_O01_D00_S01 | tf64x2h4+wm_random | EP-A-partial | tune | 0.001 | 2 | 999,424 | 977,700 | 25.92 ± 1.62 | 5.09 ± 0.73 | false | tune_1000k |
| Idea6_O01_D00_S00 | tf64x2h4+wm_trained | EP-A-partial | tune | 0.001 | 2 | 999,424 | 977,700 | 25.89 ± 4.39 | 6.02 ± 2.27 | false | tune_1000k |
| Idea4_O01_D00_S00 | tf64x2h4 | EP-A-partial | tune | 0.0003 | 2 | 999,424 | 196,162 | 25.30 ± 1.33 | 4.67 ± 0.68 | false | tune_1000k |
| Chunk_O01_D00_S00 | chunkppo_k1_h4 | EP-A-partial | tune | 0.0003 | 2 | 999,424 | 1,409,235 | 25.20 ± 0.75 | 4.80 ± 0.20 | false | tune_1000k |
| Chunk_O01_D00_S00 | chunkppo_k1_h4 | EP-A-partial | tune | 0.001 | 2 | 999,424 | 1,409,235 | 25.12 ± 0.29 | 5.64 ± 0.70 | false | tune_1000k |
| Base_O01_D00_S00 | mlp512x3 | EP-A-partial | tune | 0.003 | 2 | 999,424 | 2,438,162 | 24.57 ± 0.21 | 4.88 ± 0.10 | false | tune_1000k_lr3e-3 |
| Chunk_O01_D00_S00 | chunkppo_k1_h4 | EP-A-partial | tune | 0.003 | 2 | 999,424 | 1,409,235 | 24.53 ± 0.40 | 5.14 ± 0.27 | false | tune_1000k_lr3e-3 |
| Idea6_O01_D00_S01 | tf64x2h4+wm_random | EP-A-partial | tune | 0.003 | 2 | 999,424 | 977,700 | 24.12 ± 0.29 | 4.31 ± 0.40 | false | tune_1000k_lr3e-3 |
| Idea4_O01_D00_S00 | tf64x2h4 | EP-A-partial | tune | 0.003 | 2 | 999,424 | 196,162 | 23.72 ± 0.53 | 3.89 ± 0.15 | false | tune_1000k_lr3e-3 |
| Idea6_O01_D00_S01 | tf64x2h4+wm_random | EP-A-partial | tune | 0.0003 | 2 | 999,424 | 977,700 | 23.44 ± 0.41 | 4.19 ± 0.15 | false | tune_1000k |
| Idea6_O01_D00_S00 | tf64x2h4+wm_trained | EP-A-partial | tune | 0.0003 | 2 | 999,424 | 977,700 | 23.20 ± 0.19 | 4.34 ± 0.21 | false | tune_1000k |
| Idea4_O01_D05_S00 | tfgru64x2w128+mem+pa+hs+tp1 | EP-A-tuning | diag | 0.001 | 1 | 999,424 | 371,093 | 54.53 ± – | 21.63 ± – | false | diag |
| Idea4_O01_D04_S00 | tfgru64x2w128+mem+pa+hs | EP-A-tuning | diag | 0.001 | 1 | 999,424 | 283,603 | 52.11 ± – | 23.78 ± – | false | diag |
| Base_O02_D04_S00 | gru256+ln+skip+tp1 | EP-A-tuning | diag | 0.001 | 1 | 999,424 | 1,254,358 | 49.15 ± – | 19.77 ± – | false | diag |
| Base_O02_D02_S00 | gru256+ln+skip | EP-A-tuning | diag | 0.001 | 1 | 999,424 | 1,012,884 | 44.80 ± – | 15.28 ± – | false | diag |
| Base_O02_D07_S01 | gru256+ln+skip+tp1+lp1k3+rs0 | EP-A-tuning | tune | 0.001 | 8 | 999,424 | 1,521,622 | 52.22 ± 0.35 | 21.90 ± 0.53 | false | R5,R6 |
| Base_O02_D07_S02 | gru512+ln+skip+tp1+rs0 | EP-A-tuning | tune | 0.001 | 8 | 999,424 | 3,640,790 | 52.16 ± 0.79 | 21.67 ± 0.87 | false | R4 |
| Base_O02_D07_S04 | gru512+ln+skip+tp1+lp1k3+rs0 | EP-A-tuning | tune | 0.001 | 8 | 999,424 | 4,170,710 | 51.97 ± 0.70 | 21.17 ± 0.46 | false | R6 |
| Base_O02_D07_S00 | gru256+ln+skip+tp1+rs0 | EP-A-tuning | tune | 0.002 | 8 | 999,424 | 1,254,358 | 50.38 ± 0.37 | 20.28 ± 0.46 | false | R3 |
| Base_O02_D06_S00 | gru256+ln+skip+tp1+lp1k3 | EP-A-tuning | tune | 0.001 | 12 | 999,424 | 1,521,622 | 49.76 ± 0.56 | 19.41 ± 0.64 | false | R2,R5,R5c |
| Base_O02_D05_S00 | gru512+ln+skip+tp1 | EP-A-tuning | tune | 0.001 | 8 | 999,424 | 3,640,790 | 49.53 ± 0.44 | 19.51 ± 0.50 | false | R1 |
| Base_O02_D07_S03 | gru256+ln+skip+tp1+rs0.25 | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 1,254,358 | 49.44 ± 0.96 | 19.66 ± 1.02 | false | R4 |
| Idea4_O01_D05_S06 | tfgru64x3w128+mem+pa+hs+tp1 | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 421,077 | 49.18 ± 1.47 | 18.12 ± 1.67 | false | N |
| Idea4_O01_D01_S06 | tfgru64x2w256+mem+pa+hs | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 467,155 | 48.89 ± 1.72 | 18.13 ± 1.69 | false | FS |
| Base_O02_D06_S01 | gru256+ln+skip+tp1+lp1k6 | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 1,521,622 | 48.63 ± 0.89 | 19.65 ± 0.62 | false | R2 |
| Base_O02_D07_S03 | gru256+ln+skip+tp1+rs0.5 | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 1,254,358 | 48.50 ± 0.58 | 18.82 ± 0.89 | false | R4 |
| Base_O02_D06_S01 | gru256+ln+skip+tp1+lp0.3k3 | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 1,521,622 | 48.39 ± 0.23 | 17.93 ± 0.93 | false | R2 |
| Base_O02_D06_S02 | gru512+ln+skip+tp1+lp1k3 | EP-A-tuning | tune | 0.001 | 8 | 999,424 | 4,170,710 | 48.33 ± 0.43 | 16.93 ± 0.72 | false | R5,R6 |
| Idea4_O01_D07_S00 | tfgru64x2w128+mem+pa+hs+tp1h+rs0 | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 484,117 | 48.17 ± 2.10 | 18.97 ± 2.53 | false | R4 |
| Base_O02_D04_S00 | gru256+ln+skip+tp1 | EP-A-tuning | tune | 0.001 | 2 | 999,424 | 1,254,358 | 48.14 ± 0.36 | 18.75 ± 1.37 | false | R1 |
| Base_O02_D04_S01 | gru256+ln+skip+tp0.3 | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 1,254,358 | 48.10 ± 0.65 | 17.58 ± 1.02 | false | Kkag |
| Base_O02_D04_S00 | gru256+ln+skip+tp1 | EP-A-tuning | tune | 0.002 | 14 | 999,424 | 1,254,358 | 48.03 ± 0.44 | 17.87 ± 0.46 | false | R1 |
| Base_O02_D07_S03 | gru256+ln+skip+tp1+rs2 | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 1,254,358 | 47.98 ± 0.20 | 17.03 ± 0.53 | false | R1 |
| Base_O02_D06_S01 | gru256+ln+skip+tp1+lp3k3 | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 1,521,622 | 47.83 ± 0.29 | 19.44 ± 0.56 | false | R2 |
| Base_O02_D07_S00 | gru256+ln+skip+tp1+rs0 | EP-A-tuning | tune | 0.001 | 24 | 999,424 | 1,254,358 | 47.65 ± 0.84 | 18.49 ± 0.65 | false | R1,R3,R4 |
| Base_O02_D08_S02 | gru256+ln+skip+tp1+rp2eq | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 1,254,358 | 47.60 ± 0.60 | 17.86 ± 1.02 | false | reuse_t043 |
| Idea4_O01_D05_S02 | tfgru64x2w128+mem+pa+hs+tp3 | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 371,093 | 47.57 ± 0.98 | 15.90 ± 0.35 | false | M |
| Idea4_O01_D04_S02 | tfgru128x2w256+mem+pa+hs | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 927,635 | 47.39 ± 2.99 | 17.42 ± 2.03 | false | FS |
| Base_O02_D04_S00 | gru256+ln+skip+tp1 | EP-A-tuning | tune | 0.001 | 48 | 999,424 | 1,254,358 | 47.34 ± 0.47 | 17.85 ± 0.38 | false | Kkag,R1,R2… |
| Base_O02_D06_S00 | gru256+ln+skip+tp1+lp1k3 | EP-A-tuning | tune | 0.002 | 4 | 999,424 | 1,521,622 | 47.21 ± 0.52 | 17.68 ± 1.16 | false | R5 |
| Base_O02_D04_S02 | gru256+ln+skip+tp3 | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 1,254,358 | 46.82 ± 0.64 | 16.86 ± 0.84 | false | M |
| Idea4_O01_D05_S04 | tfgru64x2w128+mem+pa+hs+tp1h | EP-A-tuning | tune | 0.001 | 8 | 999,424 | 484,117 | 46.55 ± 0.81 | 16.73 ± 0.74 | false | M,R1 |
| Idea4_O01_D04_S06 | tfgru128x2w512+mem+pa+hs | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 1,655,187 | 46.48 ± 3.88 | 17.60 ± 2.63 | false | FS |
| Idea4_O01_D05_S04 | tfgru64x2w128+mem+pa+hs+tp1h | EP-A-tuning | tune | 0.002 | 8 | 999,424 | 484,117 | 46.42 ± 1.18 | 17.52 ± 1.09 | false | R1 |
| Idea4_O01_D04_S12 | tfgru64x2w128+mem+pa | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 282,195 | 46.27 ± 2.53 | 15.32 ± 1.87 | false | X |
| Idea4_O01_D04_S10 | tfgru64x2w128+pa+hs | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 275,283 | 46.21 ± 1.43 | 15.01 ± 0.62 | false | X |
| Idea4_O01_D04_S13 | tfgru64x2w128 | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 272,723 | 46.09 ± 2.52 | 15.78 ± 1.55 | false | X |
| Idea4_O01_D04_S09 | tfgru64x2w128+mem+pa+hs-nocand | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 282,450 | 46.05 ± 2.73 | 16.62 ± 1.32 | false | X |
| Idea4_O01_D04_S00 | tfgru64x2w128+mem+pa+hs | EP-A-tuning | tune | 0.001 | 54 | 999,424 | 283,603 | 45.95 ± 0.53 | 15.76 ± 0.35 | false | D,E,FS… |
| Idea4_O01_D04_S11 | tfgru64x2w128+mem+hs | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 282,451 | 45.76 ± 1.71 | 14.90 ± 1.21 | false | X |
| Idea4_O01_D05_S05 | tfgru64x2w256+mem+pa+hs+tp1 | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 554,645 | 45.70 ± 1.68 | 16.95 ± 1.68 | false | N |
| Base_O02_D04_S00 | gru256+ln+skip+tp1 | EP-A-tuning | tune | 0.001 | 2 | 999,424 | 1,254,358 | 45.60 ± 0.78 | 16.86 ± 0.34 | false | R3 |
| Idea4_O01_D05_S00 | tfgru64x2w128+mem+pa+hs+tp1 | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 371,093 | 45.52 ± 1.12 | 14.64 ± 0.62 | false | N |
| Base_O02_D04_S00 | gru256+ln+skip+tp1 | EP-A-tuning | tune | 0.001 | 2 | 999,424 | 1,254,358 | 45.36 ± 0.52 | 15.26 ± 0.46 | false | R3 |
| Base_O02_D04_S00 | gru256+ln+skip+tp1 | EP-A-tuning | tune | 0.0005 | 2 | 999,424 | 1,254,358 | 44.82 ± 0.67 | 14.65 ± 0.98 | false | R1 |
| Base_O02_D02_S00 | gru256+ln+skip | EP-A-tuning | tune | 0.001 | 16 | 999,424 | 1,012,884 | 44.63 ± 0.44 | 14.81 ± 0.50 | false | Kkag,baseline |
| Base_O02_D08_S00 | gru256+ln+skip+tp1+rp2 | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 1,254,358 | 44.14 ± 0.65 | 15.62 ± 0.80 | false | S |
| Idea4_O01_D04_S00 | tfgru64x2w128+mem+pa+hs | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 283,603 | 44.07 ± 0.99 | 14.39 ± 0.42 | false | K |
| Idea4_O01_D04_S00 | tfgru64x2w128+mem+pa+hs | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 283,603 | 43.96 ± 1.24 | 15.42 ± 1.44 | false | K |
| Base_O02_D03_S00 | gru512+ln+skip | EP-A-tuning | tune | 0.001 | 3 | 999,424 | 3,333,780 | 43.89 ± 0.17 | 15.02 ± 0.67 | false | baseline |
| Base_O02_D04_S00 | gru256+ln+skip+tp1 | EP-A-tuning | tune | 0.001 | 2 | 999,424 | 1,254,358 | 43.85 ± 0.12 | 14.35 ± 0.21 | false | R3 |
| Base_O02_D02_S00 | gru256+ln+skip | EP-A-tuning | tune | 0.0015 | 3 | 999,424 | 1,012,884 | 43.84 ± 0.60 | 15.10 ± 1.14 | false | baseline |
| Base_O02_D09_S03 | gru256+ln+skip+tp1+dyna_learned+wm2s16 | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 2,498,930 | 43.71 ± 0.23 | 13.62 ± 0.45 | false | S2 |
| Idea4_O01_D04_S00 | tfgru64x2w128+mem+pa+hs | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 283,603 | 43.68 ± 3.15 | 14.49 ± 1.58 | false | R |
| Base_O02_D09_S04 | gru256+ln+skip+tp1+dyna_learned+wm2s16h4e1024 | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 2,498,930 | 43.68 ± 1.54 | 13.90 ± 0.75 | false | S3 |
| Idea4_O01_D04_S02 | tfgru128x2w256+mem+pa+hs | EP-A-tuning | tune | 0.0007 | 3 | 999,424 | 927,635 | 43.47 ± 1.90 | 13.92 ± 1.63 | false | C |
| Idea4_O01_D01_S04 | tfgru64x2w256+pa | EP-A-tuning | tune | 0.0014954284394328645 | 2 | 999,424 | 448,979 | 43.17 ± 0.65 | 12.55 ± 0.64 | false | arch |
| Idea4_O01_D05_S00 | tfgru64x2w128+mem+pa+hs+tp1 | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 371,093 | 42.99 ± 1.77 | 14.39 ± 1.24 | false | N |
| Base_O02_D04_S03 | gru256+ln+skip+tp10 | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 1,254,358 | 42.81 ± 0.65 | 14.41 ± 0.37 | false | M |
| Idea4_O01_D01_S00 | tfgru64x2w256 | EP-A-tuning | tune | 0.0014954284394328645 | 2 | 999,424 | 447,827 | 42.67 ± 1.37 | 11.75 ± 0.25 | false | tune |
| Base_O02_D03_S00 | gru512+ln+skip | EP-A-tuning | tune | 0.00045 | 2 | 999,936 | 3,333,780 | 42.56 ± 0.04 | 14.94 ± 0.18 | false | arch |
| Base_O02_D03_S02 | gru512 | EP-A-tuning | tune | 0.001 | 3 | 999,424 | 2,799,634 | 42.50 ± 1.09 | 13.57 ± 1.32 | false | baseline |
| Idea4_O01_D04_S00 | tfgru64x2w128+mem+pa+hs | EP-A-tuning | tune | 0.0014954284394328645 | 23 | 999,424 | 283,603 | 42.34 ± 0.86 | 13.57 ± 0.52 | false | AB,C,D |
| Base_O02_D03_S02 | gru512 | EP-A-tuning | tune | 0.00045 | 5 | 999,936 | 2,799,634 | 42.24 ± 1.19 | 13.78 ± 0.74 | false | arch,baseline |
| Base_O02_D09_S05 | gru256+ln+skip+tp1+dyna_learned+wm2s16cond | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 2,515,378 | 41.80 ± 0.81 | 13.17 ± 0.57 | false | S4 |
| Idea4_O01_D05_S03 | tfgru64x2w128+mem+pa+hs+tp10 | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 371,093 | 41.69 ± 3.10 | 13.38 ± 1.98 | false | M |
| Base_O02_D03_S02 | gru512 | EP-A-tuning | tune | 0.0005 | 3 | 999,424 | 2,799,634 | 41.48 ± 0.53 | 12.48 ± 0.31 | false | baseline |
| Idea4_O01_D01_S03 | tfgru64x2w256+mem | EP-A-tuning | tune | 0.0014954284394328645 | 2 | 999,424 | 464,339 | 41.30 ± 1.14 | 13.99 ± 1.76 | false | arch |
| Base_O02_D03_S01 | gru384+ln+skip | EP-A-tuning | tune | 0.00045 | 2 | 999,936 | 2,009,492 | 40.90 ± 1.04 | 12.44 ± 1.15 | false | arch |
| Idea4_O01_D04_S01 | tfgru32x2w128+mem+pa+hs | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 143,475 | 40.82 ± 1.22 | 12.66 ± 0.59 | false | FS |
| Idea4_O01_D01_S06 | tfgru64x2w256+mem+pa+hs | EP-A-tuning | tune | 0.0014954284394328645 | 14 | 999,424 | 467,155 | 40.30 ± 1.14 | 11.86 ± 0.62 | false | AB,C,arch |
| Base_O02_D02_S01 | gru256+ln | EP-A-tuning | tune | 0.00045 | 2 | 999,936 | 880,788 | 40.05 ± 0.36 | 11.85 ± 0.19 | false | arch |
| Base_O02_D02_S00 | gru256+ln+skip | EP-A-tuning | tune | 0.00045 | 2 | 999,936 | 1,012,884 | 39.96 ± 0.36 | 12.43 ± 0.14 | false | tune |
| Idea4_O01_D04_S00 | tfgru64x2w128+mem+pa+hs | EP-A-tuning | tune | 0.0007 | 4 | 999,424 | 283,603 | 39.96 ± 2.45 | 12.37 ± 0.80 | false | E |
| Base_O02_D03_S02 | gru512 | EP-A-tuning | tune | 0.001 | 3 | 999,936 | 2,799,634 | 39.73 ± 1.58 | 12.32 ± 1.13 | false | baseline |
| Base_O02_D00_S00 | gru256 | EP-A-tuning | tune | 0.0014954284394328645 | 2 | 999,424 | 875,538 | 39.47 ± 1.88 | 11.04 ± 1.20 | false | tune |
| Base_O02_D02_S02 | gru256+skip | EP-A-tuning | tune | 0.00045 | 2 | 999,936 | 1,006,610 | 39.22 ± 0.39 | 12.32 ± 0.22 | false | arch |
| Idea4_O01_D04_S01 | tfgru32x2w128+mem+pa+hs | EP-A-tuning | tune | 0.0014954284394328645 | 7 | 999,424 | 143,475 | 39.18 ± 1.64 | 11.85 ± 1.12 | false | AB,C |
| Base_O02_D00_S00 | gru256 | EP-A-tuning | tune | 0.001931238688742693 | 2 | 999,424 | 875,538 | 38.72 ± 0.33 | 11.46 ± 0.40 | false | tune |
| Idea4_O01_D01_S00 | tfgru64x2w256 | EP-A-tuning | tune | 0.001421148106976322 | 2 | 999,424 | 447,827 | 38.46 ± 1.81 | 11.17 ± 0.69 | false | tune_1000k_t020 |
| Idea4_O01_D01_S06 | tfgru64x2w256+mem+pa+hs | EP-A-tuning | tune | 0.0007 | 3 | 999,424 | 467,155 | 38.45 ± 2.69 | 9.51 ± 2.10 | false | AB |
| Base_O02_D00_S00 | gru256 | EP-A-tuning | tune | 0.0013514744182656954 | 1 | 999,936 | 875,538 | 38.37 ± – | 10.93 ± – | false | tune |
| Base_O02_D02_S00 | gru256+ln+skip | EP-A-tuning | tune | 0.0013514744182656954 | 2 | 999,936 | 1,012,884 | 38.14 ± 0.34 | 10.67 ± 0.47 | false | tune |
| Idea4_O01_D01_S00 | tfgru64x2w256 | EP-A-tuning | tune | 0.001931238688742693 | 2 | 999,424 | 447,827 | 38.03 ± 4.33 | 11.29 ± 2.16 | false | tune |
| Base_O02_D09_S00 | gru256+ln+skip+tp1+dyna_learned | EP-A-tuning | tune | 0.001 | 4 | 999,424 | 2,490,963 | 37.81 ± 1.97 | 10.50 ± 1.20 | false | S1 |
| Idea4_O01_D01_S00 | tfgru64x2w256 | EP-A-tuning | tune | 0.00045 | 2 | 999,936 | 447,827 | 37.71 ± 0.87 | 11.59 ± 0.21 | false | tune |
| Idea4_O01_D01_S07 | tfgru64x2w256+hs-nocand | EP-A-tuning | tune | 0.0014954284394328645 | 2 | 999,424 | 448,338 | 37.27 ± 2.54 | 10.09 ± 2.33 | false | arch |
| Idea4_O01_D04_S03 | tfgru32x2w256+mem+pa+hs | EP-A-tuning | tune | 0.0014954284394328645 | 4 | 999,424 | 310,643 | 36.96 ± 1.36 | 10.46 ± 0.64 | false | AB |
| Base_O02_D00_S00 | gru256 | EP-A-tuning | tune | 0.00045 | 2 | 999,936 | 875,538 | 36.85 ± 0.45 | 11.63 ± 0.30 | false | tune |
| Idea4_O01_D04_S05 | tfgru96x2w256+mem+pa+hs | EP-A-tuning | tune | 0.0014954284394328645 | 2 | 999,424 | 672,819 | 36.20 ± 1.30 | 9.16 ± 0.14 | false | AB |
| Idea4_O01_D01_S06 | tfgru64x2w256+mem+pa+hs | EP-A-tuning | tune | 0.0014954284394328645 | 3 | 999,424 | 467,155 | 35.38 ± 1.15 | 9.53 ± 1.37 | false | AB |
| Base_O02_D01_S00 | cnngru32-64w256 | EP-A-tuning | tune | 0.001 | 2 | 999,424 | 1,593,618 | 34.91 ± 1.99 | 9.97 ± 1.35 | false | tune_1000k_t020 |
| Idea4_O01_D04_S04 | tfgru64x2w512+mem+pa+hs | EP-A-tuning | tune | 0.0014954284394328645 | 3 | 999,424 | 1,129,171 | 34.57 ± 2.51 | 8.93 ± 1.15 | false | AB |
| Base_O02_D02_S00 | gru256+ln+skip | EP-A-tuning | tune | 0.0003 | 2 | 999,424 | 1,012,884 | 34.50 ± 0.05 | 10.39 ± 0.36 | false | tune |
| Idea4_O01_D01_S00 | tfgru64x2w256 | EP-A-tuning | tune | 0.0017712514897125723 | 2 | 999,424 | 447,827 | 34.37 ± 1.27 | 9.53 ± 0.80 | false | tune_1000k_t020 |
| Base_O02_D02_S00 | gru256+ln+skip | EP-A-tuning | tune | 0.0014954284394328645 | 2 | 999,424 | 1,012,884 | 34.35 ± 1.38 | 7.08 ± 0.41 | false | tune |
| Idea4_O01_D01_S00 | tfgru64x2w256 | EP-A-tuning | tune | 0.001 | 2 | 999,424 | 447,827 | 34.01 ± 0.04 | 9.18 ± 0.43 | false | tune_1000k_t020 |
| Base_O02_D00_S00 | gru256 | EP-A-tuning | tune | 0.001421148106976322 | 2 | 999,424 | 875,538 | 33.79 ± 2.84 | 8.61 ± 2.15 | false | tune_1000k_t020 |
| Idea4_O01_D01_S00 | tfgru64x2w256 | EP-A-tuning | tune | 0.0004887757687193539 | 2 | 999,424 | 447,827 | 33.74 ± 1.47 | 9.70 ± 0.76 | false | tune_1000k_t020 |
| Idea4_O01_D01_S05 | tfgru64x2w256+hs | EP-A-tuning | tune | 0.0014954284394328645 | 2 | 999,424 | 449,491 | 33.46 ± 6.29 | 8.34 ± 2.71 | false | arch |
| Base_O02_D00_S00 | gru256 | EP-A-tuning | tune | 0.001 | 2 | 999,424 | 875,538 | 33.05 ± 1.41 | 8.97 ± 0.68 | false | tune_1000k_t020 |
| Idea4_O01_D01_S00 | tfgru64x2w256 | EP-A-tuning | tune | 0.0012738850924670024 | 2 | 999,424 | 447,827 | 33.00 ± 1.07 | 9.51 ± 0.74 | false | tune_1000k_t020 |
| Idea4_O01_D01_S00 | tfgru64x2w256 | EP-A-tuning | tune | 0.0005410008535061006 | 2 | 999,424 | 447,827 | 32.90 ± 0.89 | 8.54 ± 1.28 | false | tune_1000k_t020 |
| Idea4_O01_D06_S00 | tfgru64x2w128+mem+pa+hs+ev0.3 | EP-A-tuning | tune | 0.001 | 1 | 999,424 | 332,179 | 32.71 ± – | 8.61 ± – | false | L |
| Idea4_O01_D01_S06 | tfgru64x2w256+mem+pa+hs | EP-A-tuning | tune | 0.0014954284394328645 | 3 | 999,424 | 467,155 | 32.45 ± 2.08 | 7.21 ± 1.36 | false | AB |
| Base_O02_D01_S00 | cnngru32-64w256 | EP-A-tuning | tune | 0.001421148106976322 | 2 | 999,424 | 1,593,618 | 32.28 ± 2.18 | 8.01 ± 0.30 | false | tune_1000k_t020 |
| Base_O02_D01_S00 | cnngru32-64w256 | EP-A-tuning | tune | 0.0017712514897125723 | 2 | 999,424 | 1,593,618 | 31.91 ± 1.65 | 8.31 ± 0.79 | false | tune_1000k_t020 |
| Base_O02_D00_S00 | gru256 | EP-A-tuning | tune | 0.0004887757687193539 | 2 | 999,424 | 875,538 | 31.21 ± 0.89 | 8.36 ± 0.52 | false | tune_1000k_t020 |
| Idea4_O01_D04_S07 | tfgru192x2w384+mem+pa+hs | EP-A-tuning | tune | 0.0014954284394328645 | 2 | 999,424 | 1,932,115 | 31.13 ± 0.81 | 6.88 ± 0.05 | false | AB |
| Base_O02_D00_S00 | gru256 | EP-A-tuning | tune | 0.0017712514897125723 | 2 | 999,424 | 875,538 | 31.07 ± 0.12 | 7.55 ± 0.28 | false | tune_1000k_t020 |
| Base_O02_D02_S00 | gru256+ln+skip | EP-A-tuning | tune | 0.001931238688742693 | 1 | 999,424 | 1,012,884 | 30.79 ± – | 7.29 ± – | false | tune |
| Idea4_O01_D01_S00 | tfgru64x2w256 | EP-A-tuning | tune | 0.001257016020226514 | 2 | 999,424 | 447,827 | 30.72 ± 1.81 | 8.14 ± 0.93 | false | tune_1000k_t020 |
| Idea4_O01_D06_S01 | tfgru64x2w128+mem+pa+hs+ev1 | EP-A-tuning | tune | 0.001 | 1 | 999,424 | 332,179 | 30.68 ± – | 8.26 ± – | false | L |
| Base_O02_D00_S00 | gru256 | EP-A-tuning | tune | 0.0005410008535061006 | 2 | 999,424 | 875,538 | 30.66 ± 1.67 | 6.93 ± 1.10 | false | tune_1000k_t020 |
| Base_O02_D00_S00 | gru256 | EP-A-tuning | tune | 0.0012738850924670024 | 2 | 999,424 | 875,538 | 30.66 ± 0.14 | 7.75 ± 0.11 | false | tune_1000k_t020 |
| Base_O02_D02_S00 | gru256+ln+skip | EP-A-tuning | tune | 0.0002756869472522718 | 1 | 999,936 | 1,012,884 | 30.11 ± – | 8.57 ± – | false | tune |
| Base_O02_D01_S00 | cnngru32-64w256 | EP-A-tuning | tune | 0.0012738850924670024 | 2 | 999,424 | 1,593,618 | 29.51 ± 0.69 | 6.97 ± 0.56 | false | tune_1000k_t020 |
| Idea4_O01_D01_S00 | tfgru64x2w256 | EP-A-tuning | tune | 0.0020551952315165114 | 2 | 999,424 | 447,827 | 29.49 ± 1.38 | 7.17 ± 0.76 | false | tune_1000k_t020 |
| Base_O02_D08_S01 | gru256+ln+skip+tp1+rp4 | EP-A-tuning | tune | 0.001 | 8 | 999,424 | 1,254,358 | 29.36 ± 6.68 | 9.15 ± 2.28 | false | S |
| Idea4_O01_D01_S00 | tfgru64x2w256 | EP-A-tuning | tune | 0.0003 | 2 | 999,424 | 447,827 | 29.17 ± 1.53 | 6.15 ± 1.65 | false | tune |
| Base_O02_D00_S00 | gru256 | EP-A-tuning | tune | 0.0003 | 2 | 999,424 | 875,538 | 29.12 ± 1.05 | 7.73 ± 0.72 | false | tune |
| Base_O02_D00_S00 | gru256 | EP-A-tuning | tune | 0.001257016020226514 | 2 | 999,424 | 875,538 | 29.00 ± 2.25 | 6.03 ± 1.64 | false | tune_1000k_t020 |
| Base_O02_D01_S00 | cnngru32-64w256 | EP-A-tuning | tune | 0.0004887757687193539 | 2 | 999,424 | 1,593,618 | 28.75 ± 2.13 | 6.02 ± 1.55 | false | tune_1000k_t020 |
| Idea4_O01_D01_S06 | tfgru64x2w256+mem+pa+hs | EP-A-tuning | tune | 0.0003 | 3 | 999,424 | 467,155 | 28.65 ± 1.03 | 6.02 ± 0.38 | false | AB |
| Idea4_O01_D01_S00 | tfgru64x2w256 | EP-A-tuning | tune | 0.000534957510217833 | 2 | 999,424 | 447,827 | 28.21 ± 0.76 | 6.30 ± 0.39 | false | tune_1000k_t020 |
| Base_O02_D01_S00 | cnngru32-64w256 | EP-A-tuning | tune | 0.000534957510217833 | 2 | 999,424 | 1,593,618 | 28.13 ± 1.38 | 7.06 ± 0.67 | false | tune_1000k_t020 |
| Base_O02_D01_S00 | cnngru32-64w256 | EP-A-tuning | tune | 0.002437819499426042 | 2 | 999,424 | 1,593,618 | 28.13 ± 3.06 | 6.66 ± 1.53 | false | tune_1000k_t020 |
| Base_O02_D01_S00 | cnngru32-64w256 | EP-A-tuning | tune | 0.001257016020226514 | 2 | 999,424 | 1,593,618 | 27.92 ± 1.25 | 6.16 ± 0.14 | false | tune_1000k_t020 |
| Idea4_O01_D01_S00 | tfgru64x2w256 | EP-A-tuning | tune | 0.0012839121736234879 | 2 | 999,424 | 447,827 | 27.55 ± 0.22 | 6.41 ± 0.19 | false | tune_1000k_t020 |
| Base_O02_D01_S00 | cnngru32-64w256 | EP-A-tuning | tune | 0.0005410008535061006 | 2 | 999,424 | 1,593,618 | 27.28 ± 0.26 | 5.04 ± 0.23 | false | tune_1000k_t020 |
| Base_O02_D00_S00 | gru256 | EP-A-tuning | tune | 0.0003204406036786289 | 2 | 999,424 | 875,538 | 27.25 ± 0.50 | 6.39 ± 0.38 | false | tune_1000k_t020 |
| Base_O02_D00_S00 | gru256 | EP-A-tuning | tune | 0.000534957510217833 | 2 | 999,424 | 875,538 | 27.18 ± 0.38 | 6.06 ± 0.05 | false | tune_1000k_t020 |
| Idea4_O01_D01_S00 | tfgru64x2w256 | EP-A-tuning | tune | 0.0003204406036786289 | 2 | 999,424 | 447,827 | 27.01 ± 0.30 | 6.25 ± 0.10 | false | tune_1000k_t020 |
| Idea4_O01_D01_S00 | tfgru64x2w256 | EP-A-tuning | tune | 0.0005276055888076168 | 2 | 999,424 | 447,827 | 27.00 ± 0.20 | 6.90 ± 0.01 | false | tune_1000k_t020 |
| Idea4_O01_D04_S06 | tfgru128x2w512+mem+pa+hs | EP-A-tuning | tune | 0.0014954284394328645 | 2 | 999,424 | 1,655,187 | 26.39 ± 3.22 | 4.95 ± 1.58 | false | AB |
| Base_O02_D01_S00 | cnngru32-64w256 | EP-A-tuning | tune | 0.0003204406036786289 | 2 | 999,424 | 1,593,618 | 26.20 ± 0.29 | 5.06 ± 0.20 | false | tune_1000k_t020 |
| Base_O02_D00_S00 | gru256 | EP-A-tuning | tune | 0.0012839121736234879 | 2 | 999,424 | 875,538 | 26.16 ± 1.68 | 6.10 ± 0.42 | false | tune_1000k_t020 |
| Base_O02_D01_S00 | cnngru32-64w256 | EP-A-tuning | tune | 0.0012839121736234879 | 2 | 999,424 | 1,593,618 | 26.15 ± 0.36 | 6.42 ± 0.09 | false | tune_1000k_t020 |
| Base_O02_D01_S00 | cnngru32-64w256 | EP-A-tuning | tune | 0.0005276055888076168 | 2 | 999,424 | 1,593,618 | 25.83 ± 0.75 | 5.79 ± 0.53 | false | tune_1000k_t020 |
| Base_O02_D00_S00 | gru256 | EP-A-tuning | tune | 0.002437819499426042 | 2 | 999,424 | 875,538 | 25.77 ± 0.52 | 4.27 ± 0.43 | false | tune_1000k_t020 |
| Base_O02_D00_S00 | gru256 | EP-A-tuning | tune | 0.0016261659014646182 | 2 | 999,424 | 875,538 | 25.73 ± 0.85 | 6.03 ± 0.61 | false | tune_1000k_t020 |
| Base_O02_D00_S00 | gru256 | EP-A-tuning | tune | 0.0005276055888076168 | 2 | 999,424 | 875,538 | 25.71 ± 0.25 | 6.07 ± 0.34 | false | tune_1000k_t020 |
| Idea4_O01_D01_S00 | tfgru64x2w256 | EP-A-tuning | tune | 0.0016261659014646182 | 2 | 999,424 | 447,827 | 25.55 ± 1.01 | 5.27 ± 1.36 | false | tune_1000k_t020 |
| Base_O02_D00_S00 | gru256 | EP-A-tuning | tune | 0.0002756869472522718 | 1 | 999,936 | 875,538 | 25.48 ± – | 6.71 ± – | false | tune |
| Idea4_O01_D04_S02 | tfgru128x2w256+mem+pa+hs | EP-A-tuning | tune | 0.0014954284394328645 | 2 | 999,424 | 927,635 | 25.43 ± 1.33 | 4.60 ± 1.32 | false | AB |
| Base_O02_D01_S00 | cnngru32-64w256 | EP-A-tuning | tune | 0.0020551952315165114 | 2 | 999,424 | 1,593,618 | 25.38 ± 0.84 | 5.02 ± 0.15 | false | tune_1000k_t020 |
| Base_O02_D00_S00 | gru256 | EP-A-tuning | tune | 0.0024325440420671935 | 2 | 999,424 | 875,538 | 25.32 ± 0.43 | 4.83 ± 0.20 | false | tune_1000k_t020 |
| Idea4_O01_D01_S00 | tfgru64x2w256 | EP-A-tuning | tune | 0.0020278336410034887 | 2 | 999,424 | 447,827 | 24.75 ± 1.81 | 5.72 ± 1.06 | false | tune_1000k_t020 |
| Base_O02_D01_S00 | cnngru32-64w256 | EP-A-tuning | tune | 0.0016261659014646182 | 2 | 999,424 | 1,593,618 | 24.56 ± 1.55 | 5.10 ± 0.85 | false | tune_1000k_t020 |
| Base_O02_D00_S00 | gru256 | EP-A-tuning | tune | 0.0020278336410034887 | 2 | 999,424 | 875,538 | 24.35 ± 0.67 | 5.36 ± 0.38 | false | tune_1000k_t020 |
| Base_O02_D00_S00 | gru256 | EP-A-tuning | tune | 0.0020551952315165114 | 2 | 999,424 | 875,538 | 24.28 ± 0.04 | 4.77 ± 0.32 | false | tune_1000k_t020 |
| Base_O02_D01_S00 | cnngru32-64w256 | EP-A-tuning | tune | 0.0020278336410034887 | 2 | 999,424 | 1,593,618 | 24.02 ± 0.04 | 4.90 ± 0.19 | false | tune_1000k_t020 |
| Base_O02_D01_S00 | cnngru32-64w256 | EP-A-tuning | tune | 0.0020446409632361214 | 2 | 999,424 | 1,593,618 | 23.83 ± 1.14 | 4.83 ± 0.67 | false | tune_1000k_t020 |
| Idea4_O01_D01_S00 | tfgru64x2w256 | EP-A-tuning | tune | 0.0020446409632361214 | 2 | 999,424 | 447,827 | 23.44 ± 0.36 | 4.45 ± 0.26 | false | tune_1000k_t020 |
| Idea4_O01_D01_S00 | tfgru64x2w256 | EP-A-tuning | tune | 0.002437819499426042 | 2 | 999,424 | 447,827 | 22.90 ± 2.91 | 4.35 ± 1.23 | false | tune_1000k_t020 |
| Base_O02_D00_S00 | gru256 | EP-A-tuning | tune | 0.0020446409632361214 | 2 | 999,424 | 875,538 | 22.68 ± 0.40 | 4.36 ± 0.22 | false | tune_1000k_t020 |
| Idea4_O01_D04_S08 | tfgru256x2w512+mem+pa+hs | EP-A-tuning | tune | 0.0014954284394328645 | 2 | 999,424 | 3,297,043 | 12.22 ± 4.72 | 1.41 ± 0.49 | false | AB |
| Base_O02_D07_S04 | gru768+ln+skip+tp1+rs0 | EP-A-tuning-P5-contested-reward-coefficient | tune | 0.001 | 4 | 999,424 | 7,337,942 | 54.35 ± 0.45 | 23.75 ± 0.11 | false | R7 |
| Base_O02_D07_S02 | gru512+ln+skip+tp1+rs0 | EP-A-tuning-P5-contested-reward-coefficient | tune | 0.001 | 4 | 999,424 | 4,557,782 | 52.68 ± 0.56 | 22.06 ± 1.39 | false | R7 |
| Base_O02_D07_S04 | gru1024+ln+skip+tp1+rs0 | EP-A-tuning-P5-contested-reward-coefficient | tune | 0.001 | 8 | 999,424 | 13,656,022 | 51.51 ± 0.56 | 20.52 ± 0.57 | false | R7 |
| Base_O02_D04_S00 | gru256+ln+skip+tp1 | diag-2M | tune | 0.001 | 2 | 1,998,848 | 1,254,358 | 57.66 ± 0.90 | 25.59 ± 1.84 | false | D2M |
| Base_O02_D04_S00 | gru256+ln+skip+tp1 | diag-3M | tune | 0.001 | 2 | 2,998,272 | 1,254,358 | 66.34 ± 0.80 | 33.41 ± 0.30 | false | D3M |
| Base_O02_D04_S00 | gru256+ln+skip+tp1 | diag-4M | tune | 0.001 | 2 | 3,997,696 | 1,254,358 | 65.53 ± 0.15 | 31.86 ± 0.24 | false | D4M |
| Base_O02_D04_S00 | gru256+ln+skip+tp1 | diag-data-scaling | diag | 0.001 | 4 | 4,997,120 | 1,254,358 | 67.46 ± 0.77 | 34.34 ± 0.71 | false | S |
| Base_O02_D04_S00 | gru256+ln+skip+tp1 | diag-data-scaling | diag | 0.001 | 4 | 1,998,848 | 1,254,358 | 60.41 ± 1.53 | 28.11 ± 1.28 | false | S |
| Base_O02_D09_S00 | gru256+ln+skip+tp1+dyna_learned | diag-dyna-model | diag | 0.001 | 1 | 999,424 | 2,490,963 | 38.60 ± – | 13.07 ± – | false | D |
| Base_O02_D09_S02 | gru256+ln+skip+tp1+dyna_hybrid_oracle_obssim_rewsim | oracle-diag-factorial | tune | 0.001 | 2 | 999,424 | 2,498,930 | 55.53 ± 0.61 | 22.86 ± 0.93 | true | F |
| Base_O02_D09_S02 | gru256+ln+skip+tp1+dyna_hybrid_oracle_obsmodel_rewsim | oracle-diag-factorial | tune | 0.001 | 2 | 999,424 | 2,498,930 | 49.83 ± 0.15 | 18.24 ± 0.24 | true | F |
| Base_O02_D09_S06 | gru256+ln+skip+tp1+dyna_hybrid_oracle_obssim_rewmodelv3mem64 | oracle-diag-factorial | tune | 0.001 | 2 | 999,424 | 2,657,490 | 46.93 ± 0.83 | 13.93 ± 1.22 | true | rewmem_t044 |
| Base_O02_D09_S02 | gru256+ln+skip+tp1+dyna_hybrid_oracle_obsmodel_rewmodel | oracle-diag-factorial | tune | 0.001 | 2 | 999,424 | 2,498,930 | 43.24 ± 0.32 | 12.60 ± 0.05 | true | F |
| Base_O02_D09_S02 | gru256+ln+skip+tp1+dyna_hybrid_oracle_obssim_rewmodel | oracle-diag-factorial | tune | 0.001 | 2 | 999,424 | 2,498,930 | 41.57 ± 0.70 | 12.77 ± 1.01 | true | F |
| Base_O02_D09_S08 | gru256+ln+skip+tp1+rewheads_oracle_diag | oracle-diag-reward-heads | diag | 0.001 | 2 | 999,424 | 1,254,358 | 48.86 ± 0.11 | 19.62 ± 1.80 | true | rewmem_t044 |
| Base_O02_D09_S01 | gru256+ln+skip+tp1+dyna_oracle | oracle-upper-bound | tune | 0.001 | 8 | 999,424 | 1,254,358 | 58.72 ± 1.05 | 26.17 ± 1.17 | true | S1,S2 |
| Base_O01_D00_S00 | mlp512x3 | reference | final | 0.001 | 10 | 0 | 2,438,162 | 10.17 ± 0.15 | 1.75 ± 0.03 | false | reference |

### Failed / interrupted runs  (excluded from every aggregate above)

| experiment | status | end_reason | model_id | runs |
|---|---|---|---|---|
| phase-1 | FAILED | oom | Base_O02_D09_S00 | 1 |
| phase-1 | FAILED | oom | Base_O02_D09_S03 | 5 |
| phase-1 | FAILED | oom | Idea4_O01_D01_S00 | 4 |
| phase-1 | KILLED | interrupted | Idea4_O01_D06_S00 | 1 |
| side-botsystem | KILLED | interrupted | Idea4_O01_D01_S08 | 4 |
| side-botsystem | KILLED | interrupted | Idea4_O01_D01_S09 | 1 |
| side-botsystem | KILLED | interrupted | Idea4_O01_D01_S10 | 1 |
| side-botsystem | KILLED | interrupted | Idea4_O01_D01_S11 | 2 |
| side-botsystem | KILLED | interrupted | Idea4_O01_D01_S12 | 1 |
| side-botsystem | KILLED | interrupted | Idea4_O01_D01_S13 | 27 |
