# Reproduction of block Z (TASK-20261226-048, b12; 2026-12-27)

**Outcome.** Evaluating the saved parameters again gives the stored metrics exactly, for all 50 runs. Training again with the
same seed does not always give the same numbers: of three reruns, one is equal and two differ. A rerun is not a result: it
replaces no original, counts as no seed and is not in MLflow.

Manifest: [MANIFEST.csv](MANIFEST.csv) (one row per run behind a `pass` row of the conformance table; `scripts/paper/build_manifest.py`).
The script below takes the 50 block Z rows. Environment and lock file: [ENVIRONMENT.md](ENVIRONMENT.md).
Files: `docs/experiments/2026-12-26_phase1_final/results/REPRO/`.

## 1. Three reruns of training

Made by `scripts/reproduce_phase1.sh Z1 192 Z2 192 Z3 192`: one private Kaggle 2 x T4 kernel
(`dpod-repro-f9158af-1227-004747`), the recorded commit `f9158af4124f0a2bf83da9b14b5341353226b537`, the recorded commands
with only the output paths changed. Same Kaggle image and GPU driver (580.178.04) as the block Z kernels. Train seed 192,
evaluation seed 574. Files are named `REPRO__<arm>__s192.json`; inside they keep the original role, protocol and gate id,
so the name and the directory are what mark them.

| run | reward_pct original -> rerun (difference) | score_pct original -> rerun (difference) | largest difference of the 22 rates (points) |
|---|---|---|---|
| Z1 seed 192 | 45.77 -> 45.77 (0.00) | 17.42 -> 17.42 (0.00) | 0.00 |
| Z2 seed 192 | 50.11 -> 47.76 (-2.34) | 20.56 -> 18.15 (-2.41) | 25.39 |
| Z3 seed 192 | 49.70 -> 50.25 (+0.55) | 19.23 -> 19.00 (-0.23) | 41.41 |

All 22 rate differences per run: `REPRO/repro-f9158af-1227-004747/comparison.txt` (and `comparison.json`).
In Z1 the 10 stored points of the training curve and the mean episode length are equal too. In Z2 and Z3 all 10 points
differ, from the first one on. The cause was not examined.

## 2. Same-seed spread seen before

Every group of stored result files with the same arm, config, seed and test seed and at least two different runs:
[SAME_SEED_REPEATS.csv](SAME_SEED_REPEATS.csv) (`scripts/paper/same_seed_repeats.py`; the runs can be at different
commits). Spread = max - min within a seed.

Same GPU model, every group:

| arm | GPU | seed | reward_pct spread | score_pct spread | runs |
|---|---|---|---|---|---|
| GRU-TP | Tesla T4 | 7400 | 0.00 | 0.00 | TASK-046 E2 and E1 log run |
| GRU-TP | Tesla T4 | 7401 | 0.48 | 0.72 | TASK-046 E2 and E1 log run |
| GRU-TP | Tesla T4 | 7402 | 1.28 | 3.70 | TASK-046 E2 and TASK-048 E1 extension |
| GRU-TP | Tesla T4 | 7403 | 2.29 | 2.81 | TASK-046 E2 and TASK-048 E1 extension |
| GRU-TP | RTX 3060 Ti | 7100 | 1.62 | 0.89 | TASK-041 and TASK-044 |
| GRU-TP | RTX 3060 Ti | 7101 | 0.25 | 0.64 | TASK-041 and TASK-044 |

Across GPU models (not the case of a Kaggle rerun; several arms):

| GPUs | seeds | reward_pct spread, median / max | score_pct spread, median / max |
|---|---|---|---|
| RTX 3060 Ti and Tesla T4 | 40 | 1.71 / 10.64 | 1.26 / 5.86 |
| Tesla T4 and CPU | 10 | 1.40 / 4.67 | 1.45 / 3.92 |

The compliance audit of 2026-12-22 also quotes up to 9.1 reward for early Truck / CNN-GRU runs and up to 3.4 in TASK-027
(`docs/experiments/2026-12-22_phase1_recovery/COMPLIANCE_AUDIT.md`).

**Reading.** Z1 and Z3 lie inside the T4 spread. Z2 differs by 2.34 in `reward_pct`, slightly more than the largest of the
four earlier T4 repeats (2.29); its `score_pct` difference (2.41) is inside (largest 3.70). The T4 sample is small (4
seeds, one arm), so its maximum is no bound. Single achievement rates can move by tens of points between two runs of one seed.

## 3. Evaluation only: all 50 saved parameter files

Kernel `dpod-t048-reeval-z` (2 x T4, commit `0805626`): `scripts/eval_saved_params.py` over the parameters in the output of
the two block Z kernels, mounted with `--kernel-source`. All 50 files have the SHA-256 of the manifest (that is, of
`output/phase1/final_t048/params/`). No training. Compared per file: `reward_pct`, `score_pct`, the 22 rates and the mean
episode length. Table from `scripts/paper/reeval_summary.py` on `REPRO/t048-reeval-z/reeval_Z.json`:

| arm | runs | exact | largest abs. difference reward_pct | score_pct | one achievement rate (points) | episode length |
|---|---|---|---|---|---|---|
| Z0 | 10 | 10 | 0 | 0 | 0 | 0 |
| Z1 | 10 | 10 | 0 | 0 | 0 | 0 |
| Z2 | 10 | 10 | 0 | 0 | 0 | 0 |
| Z3 | 10 | 10 | 0 | 0 | 0 | 0 |
| Z4 | 10 | 10 | 0 | 0 | 0 | 0 |

This holds for the same GPU model, image and package versions. It was not tried on another backend.

## How to rerun

```bash
scripts/reproduce_phase1.sh ARM SEED [ARM SEED ...]      # Kaggle; needs the main checkout's kaggle.json and Docker
scripts/reproduce_phase1.sh --local ARM SEED             # this machine: CUDA GPU and the pinned versions
```

`--local` has not been run: no machine with the pinned versions and a CUDA GPU was used for this task.
