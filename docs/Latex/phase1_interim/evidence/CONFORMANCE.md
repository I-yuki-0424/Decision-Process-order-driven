# Conformance audit of the Phase-1 results (TASK-20261226-048, a4 and c1)

Written 2026-12-26 (a4: existing results), extended 2026-12-27 (c1: block Z, E1 extension, reruns). The auditor ran none of these experiments, changed no result file and trained nothing.

**Outcome: 118 of 158 rows pass, 40 fail.** All 22 rows of the new runs pass; one new comparison fails (`cmp-Z-truck`). The paper may quote only rows with verdict `pass`. A failing row is not quoted, not even with a caveat;
the P5-contested rows may be named in the deviations section only, as contested. What happens to each failing row is in [RERUN_LIST.md](RERUN_LIST.md).

What this changes for the paper:

* **Gates of block Z, recomputed here from the 22 rates per seed with separate code:** G1.0 met, G1.1 relation met (third gate block of that arm), G1.2 not met. They agree with [RESULTS.md](../../../experiments/2026-12-26_phase1_final/RESULTS.md).
* **Learned and simulator Dyna are quoted from the reruns** (`T048-*`, `cmp-R-*`), never from the TASK-041 files, which stay failed.
* **The predictor table is quoted from `cmp-E1-4seeds`**; the trees come from Kaggle.
* **The E3 NO-GO as a verdict against the line 56.5 stays failed.** The lane check ended "not resolved". The E3 values and their differences to the same-lane controls pass (`cmp-E3-E2`).
* **Truck against the GRU cannot be quoted as a comparison** in any form, block Z included: rule P9 (equal tuning) was violated and nothing repaired it.
* **Earlier pooled numbers fail when they mix the PC GPU and the T4:** GRU-TP over 70 seeds, TP1h over 50, G4 over 80, and "GRU-TP minus G4" over 4 blocks. Pools of the T4 blocks replace them (below).
* **The recipe screen of TASK-027 (R1, R3-R6) fails.** Recipe claims must rest on TASK-026. For learning-rate shapes (cosine, knee) and lambda 0.9 no conforming result is left.

**Line ends.** Some of the oldest runs (TASK-024, TASK-025) were started from a Windows checkout. Their stored `code_sha256` is matched only when the sources are hashed with CRLF line ends; the
script tries both forms. The code is the same.

Re-check (network needed; exit 1 on any disagreement with the tables):

```bash
python3 scripts/paper/check_conformance.py      # -v lists every row
```

## Items

All must hold.

| item | content | checked by |
|---|---|---|
| 1 | schema v2 through `load_result`, all fields, clean tree, library versions, every seed with its metrics, parameter counts | script; it also recomputes the metrics, means and SE from the stored achievement rates |
| 2 | commit on a branch of the remote, arm in that code, command known | script: `code_sha256` recomputed from the recorded commit. Command: reading |
| 3 | result file, plain copy and LFS object on the remote | script, by object id |
| 4 | seeds follow their role; every seed of the block is there | script; "no selection on evaluation seeds": reading |
| 5 | one craftax version and one compute lane inside a comparison | script; lane = device and versions of jax, jaxlib, flax, optax, craftax |
| 6 | no open audit finding | script: evaluator commit, reward label. Everything else: reading |

In the last column, `fails (n)` is found by the script and `judged (n)` by reading. An "open finding" is one in
[COMPLIANCE_AUDIT.md](../../../experiments/2026-12-22_phase1_recovery/COMPLIANCE_AUDIT.md) or in the `RELIABILITY.md` of
[TASK-046](../../../experiments/2026-12-23_predictor_ab_oracle_limits/RELIABILITY.md) or [TASK-047](../../../experiments/2026-12-26_offpolicy_recurrent/RELIABILITY.md)
that no later ruling, rerun or correction has closed.

For the runs of TASK-048 the script also checks: the commit is on `origin/main` and contains the pre-registration (reruns: amendment 1), and that text is unchanged; the job file at that commit gives exactly the stored
settings; the settings equal the source file (block Z) or the original file (reruns); the kernel recorded the same commit and one attempt with exit code 0; compared runs have one code hash, block Z also one commit;
each parameter file matches `SHA256SUMS` and is on the remote; seeds 192-201 / 574-583 occur in no other result file, except the
ordered reproduction reruns `results/REPRO/<run>/REPRO__<arm>__s<seed>.json` (see the note).

**Note of 2026-12-27: this check was relaxed after it had failed.** The table was made before the reruns Z1, Z2 and Z3 on seed 192 ([REPRODUCTION.md](REPRODUCTION.md)) were in the repository. With them the script reported 9 mismatches: item 4 for all
nine rows that use block Z. The owner had ordered these reruns to test the reproduction script; they are not results. The script now accepts a file only if its path has the form above, the original in `results/Z/` exists,
all top-level fields except `per_seed` and the means and SE of the two metrics are equal (so also config and commit), the train and evaluation seeds are equal, and neither a row of this file nor `MANIFEST.csv` covers it. Any other file with a
block Z seed still fails, also inside `results/REPRO/`. No verdict in the tables changed.

## Block Z, recomputed

Mean, SE (sample SD / sqrt(10)) and mean - 2 SE of the ten seeds, `reward_pct` / `score_pct`. Reference lines: Dedieu et al. 2025, Table 1 (image observation; ours is symbolic).

| row | mean | SE | mean - 2 SE | rule | verdict |
|---|---|---|---|---|---|
| T048-Z0 | 33.53 / 9.26 | 0.57 / 0.39 | 32.39 / 8.49 | none | - |
| T048-Z1 | 47.10 / 16.68 | 0.33 / 0.49 | 46.44 / 15.69 | G1.0: mean >= 42.7 / 9.6 | met |
| T048-Z2 | 49.26 / 18.57 | 0.40 / 0.57 | 48.47 / 17.44 | G1.1: mean - 2 SE > 47.40 / 10.71, 1,254,358 <= 4.0M parameters | met |
| T048-Z3 | 49.30 / 19.71 | 0.54 / 0.58 | 48.22 / 18.56 | G1.2: mean - 2 SE > 55.49 / 16.77 | **not met** (reward) |
| T048-Z4 | 46.46 / 15.99 | 1.60 / 1.54 | 43.25 / 12.91 | none | - |

## Pools that replace failing ones

Computed from the files of the named rows, mean +- SE, `reward_pct` / `score_pct`. T4, craftax 1.6.1. The seed blocks were run for other purposes, so these are descriptive.

| row | seeds | value |
|---|---|---|
| pool-GRUTP-T4 | 50 | 48.51 +- 0.18 / 18.51 +- 0.24 |
| pool-TP1h-T4 | 40 | 49.02 +- 0.62 / 18.27 +- 0.56 |
| pool-G4-T4 | 40 | 45.55 +- 0.25 / 15.69 +- 0.19 |
| cmp-GRUTP-G4-T4 | 30 per arm | +3.01 +- 0.41 / +2.70 +- 0.38 (independent samples) |

## TASK-024 and TASK-025: gate blocks

| id | result files | role | evidence level | verdict | failing item or note |
|---|---|---|---|---|---|
| T024-G4 | `docs/experiments/2026-10-05_truck_scale_study/results/final/G4__s*.json` | final | gate block | pass | blocks 62-71 and 72-81, one lane (PC GPU); evidence for G1.0 |
| T025-G4-A | `docs/experiments/2026-10-08_phase1_push/results/finalA/G4__s*.json` | final | gate block | pass | PC GPU |
| T025-G4-B | `docs/experiments/2026-10-08_phase1_push/results/finalB/G4__s*.json` | final | gate block | pass | T4 |
| T025-G4-C | `docs/experiments/2026-10-08_phase1_push/results/finalC/G4__s*.json` | final | gate block | pass | T4 |
| T025-G4-D | `docs/experiments/2026-10-08_phase1_push/results/finalD/G4__s*.json` | final | gate block | pass | PC GPU; added for power (amendment 4) |
| T025-G4-E | `docs/experiments/2026-10-08_phase1_push/results/finalE/G4__s*.json` | final | gate block | pass | T4; added for power (amendment 5) |
| T025-G4-H | `docs/experiments/2026-10-08_phase1_push/results/finalH/G4__s*.json` | final | gate block | pass | T4 |
| T025-GRUTP-A | `docs/experiments/2026-10-08_phase1_push/results/finalA/G4TP1__s*.json` | final | gate block | pass | PC GPU; first G1.1 attempt, missed the reward line by 0.02 |
| T025-GRUTP-B | `docs/experiments/2026-10-08_phase1_push/results/finalB/G4TP1__s*.json` | final | gate block | pass | T4; replication block. The arm became a gate candidate after this block (amendment 3), so it is no gate evidence for GRU-TP |
| T025-GRUTP-C | `docs/experiments/2026-10-08_phase1_push/results/finalC/G4TP1__s*.json` | final | gate block | pass | T4; replication |
| T025-GRUTP-F | `docs/experiments/2026-10-08_phase1_push/results/finalF/G4TP1__s*.json` | final | gate block | pass | PC GPU; replication |
| T025-GRUTP-G | `docs/experiments/2026-10-08_phase1_push/results/finalG/G4TP1__s*.json` | final | gate block | pass | T4; replication |
| T025-GRUTP-H | `docs/experiments/2026-10-08_phase1_push/results/finalH/G4TP1__s*.json` | final | gate block | pass | T4; replication |
| T025-GRUTP-I | `docs/experiments/2026-10-08_phase1_push/results/finalI/G4TP1__s*.json` | final | gate block | pass | T4; second registered G1.1 attempt (amendment 9). Quote it only together with block A |
| T025-TP1h-C | `docs/experiments/2026-10-08_phase1_push/results/finalC/TP1h__s*.json` | final | gate block | pass | T4; post-hoc arm, added after block B with a config fixed before it |
| T025-TP1h-F | `docs/experiments/2026-10-08_phase1_push/results/finalF/TP1h__s*.json` | final | gate block | pass | PC GPU; post-hoc arm |
| T025-TP1h-G | `docs/experiments/2026-10-08_phase1_push/results/finalG/TP1h__s*.json` | final | gate block | pass | T4; post-hoc arm |
| T025-TP1h-H | `docs/experiments/2026-10-08_phase1_push/results/finalH/TP1h__s*.json` | final | gate block | pass | T4; post-hoc arm |
| T025-TP1h-I | `docs/experiments/2026-10-08_phase1_push/results/finalI/TP1h__s*.json` | final | gate block | pass | T4; its only registered G1.1 block; misses the line |

## TASK-026: capacity and recipe screen

Lane: 4-core CPU of a cloud session, jax 0.12.0, craftax 1.6.1 (neither the PC nor the VPS).

| id | result files | role | evidence level | verdict | failing item or note |
|---|---|---|---|---|---|
| T026-R0 | `docs/experiments/2026-10-19_phase1_g12_tuning/results/R1/R0__s*.json` | tune | tuning seeds | pass | reference GRU-TP, 4 seeds |
| T026-R1 | `docs/experiments/2026-10-19_phase1_g12_tuning/results/R1/R1__s*.json` | tune | tuning seeds | pass | learning rate 2e-3, 2 seeds |
| T026-R2 | `docs/experiments/2026-10-19_phase1_g12_tuning/results/R1/R2__s*.json` | tune | tuning seeds | pass | learning rate 5e-4, 2 seeds |
| T026-R3 | `docs/experiments/2026-10-19_phase1_g12_tuning/results/R1/R3__s*.json` | tune | tuning seeds | pass | entropy 0.02, 2 seeds |
| T026-R4 | `docs/experiments/2026-10-19_phase1_g12_tuning/results/R1/R4__s*.json` | tune | tuning seeds | pass | gamma 0.99 and lambda 0.8, 2 seeds |
| T026-R5 | `docs/experiments/2026-10-19_phase1_g12_tuning/results/R1/R5__s*.json` | tune | tuning seeds | pass | width 512, 4 seeds |
| T026-R6 | `docs/experiments/2026-10-19_phase1_g12_tuning/results/R1/R6__s*.json` | tune | tuning seeds | pass | 32 envs x 128 steps, 2 seeds |
| T026-R7 | `docs/experiments/2026-10-19_phase1_g12_tuning/results/R1/R7__s*.json` | tune | tuning seeds | pass | 8 epochs, 2 seeds |
| T026-R8 | `docs/experiments/2026-10-19_phase1_g12_tuning/results/R3/R8__s*.json` | tune | tuning seeds | pass | 32 x 64, 2 seeds |
| T026-R9 | `docs/experiments/2026-10-19_phase1_g12_tuning/results/R3/R9__s*.json` | tune | tuning seeds | pass | 16 x 64, 2 seeds |
| T026-R10 | `docs/experiments/2026-10-19_phase1_g12_tuning/results/R3/R10__s*.json` | tune | tuning seeds | pass | 32 x 32, 2 seeds |

## TASK-027: latent prediction, reward coefficient, recipe

| id | result files | role | evidence level | verdict | failing item or note |
|---|---|---|---|---|---|
| T027-J-GRUTP | `docs/experiments/2026-10-22_sample_efficiency/results/finalJ/G4TP1__s*.json` | final | gate block | pass | T4; same-seed control |
| T027-J-LP | `docs/experiments/2026-10-22_sample_efficiency/results/finalJ/G_lp1__s*.json` | final | gate block | pass | T4; config chosen on tuning seeds only, partly from R5c, which fails below: quote the block, not the selection |
| T027-R2-G4TP1 | `docs/experiments/2026-10-22_sample_efficiency/results/R2/G4TP1__s*.json` | tune | tuning seeds | pass | control; `tuning_budget` still says TASK-025 |
| T027-R2-G_lp03 | `docs/experiments/2026-10-22_sample_efficiency/results/R2/G_lp03__s*.json` | tune | tuning seeds | pass | coefficient 0.3; `tuning_budget` still says TASK-025 |
| T027-R2-G_lp1 | `docs/experiments/2026-10-22_sample_efficiency/results/R2/G_lp1__s*.json` | tune | tuning seeds | pass | coefficient 1; `tuning_budget` still says TASK-025 |
| T027-R2-G_lp1k6 | `docs/experiments/2026-10-22_sample_efficiency/results/R2/G_lp1k6__s*.json` | tune | tuning seeds | pass | coefficient 1, 6 steps; `tuning_budget` still says TASK-025 |
| T027-R2-G_lp3 | `docs/experiments/2026-10-22_sample_efficiency/results/R2/G_lp3__s*.json` | tune | tuning seeds | pass | coefficient 3; `tuning_budget` still says TASK-025 |
| T027-R1 | `docs/experiments/2026-10-22_sample_efficiency/results/R1/*.json` | tune | tuning seeds | fail | fails (2)(6): commit 965606ae is on no branch of the remote; `G_rs0` and `G_rs2` trained with a changed reward under a plain label |
| T027-R3 | `docs/experiments/2026-10-22_sample_efficiency/results/R3/*.json` | tune | tuning seeds | fail | fails (1)(6): `git_dirty` true; arms with a changed reward under a plain label |
| T027-R4 | `docs/experiments/2026-10-22_sample_efficiency/results/R4/*.json` | tune | tuning seeds | fail | fails (1)(6): `git_dirty` true; arms with a changed reward under a plain label |
| T027-R5 | `docs/experiments/2026-10-22_sample_efficiency/results/R5/*.json` | tune | tuning seeds | fail | fails (1)(6): `git_dirty` true; arms with a changed reward under a plain label |
| T027-R5c | `docs/experiments/2026-10-22_sample_efficiency/results/R5c/*.json` | tune | tuning seeds | fail | fails (1): `git_dirty` true |
| T027-R6 | `docs/experiments/2026-10-22_sample_efficiency/results/R6/*.json` | tune | tuning seeds | fail | fails (1)(6): `git_dirty` true; arms with a changed reward under a plain label |
| T027-J-rs0lp1 | `docs/experiments/2026-10-22_sample_efficiency/results/finalJ/G_rs0_lp1__s*.json` | final | gate block | fail | judged (6): changed training reward, P5 ruling open. Deviations section only, as contested |
| T027-J-rs0w512 | `docs/experiments/2026-10-22_sample_efficiency/results/finalJ/G_rs0_ent005_w512__s*.json` | final | gate block | fail | judged (6): as T027-J-rs0lp1 |
| T027-K-rs0w512 | `docs/experiments/2026-10-22_sample_efficiency/results/finalK/G_rs0_ent005_w512__s*.json` | final | gate block | fail | judged (6): as T027-J-rs0lp1; the block has no control |

## TASK-028 and TASK-043: data scaling and reuse

| id | result files | role | evidence level | verdict | failing item or note |
|---|---|---|---|---|---|
| T028-S05M | `docs/experiments/2026-10-25_data_scaling_reuse/results/S05M__s*.json` | tune | tuning seeds | pass | 0.5M steps, label EP-A-mini |
| T028-S1M | `docs/experiments/2026-10-25_data_scaling_reuse/results/S1M__s*.json` | tune | tuning seeds | pass | control at 1M steps |
| T028-S2M | `docs/experiments/2026-10-25_data_scaling_reuse/results/S2M__s*.json` | diag | diagnostic | pass | 2M steps: over the EP-A budget, labelled so |
| T028-S5M | `docs/experiments/2026-10-25_data_scaling_reuse/results/S5M__s*.json` | diag | diagnostic | pass | 5M steps: over the EP-A budget, labelled so |
| T028-RP2 | `docs/experiments/2026-10-25_data_scaling_reuse/results/RP2__s*.json` | tune | tuning seeds | pass | also doubles the optimiser steps: says nothing about reuse alone |
| T028-RP4e2 | `docs/experiments/2026-10-25_data_scaling_reuse/results/RP4e2__s*.json` | tune | tuning seeds | pass | as RP2; KL spikes in every run, all finite |
| T028-RP4 | `docs/experiments/2026-10-25_data_scaling_reuse/results/RP4__s*.json` | tune | tuning seeds | fail | judged (6): COMPLIANCE_AUDIT section 6, two of four runs diverged and score 0 |
| T043-C0 | `docs/experiments/2026-12-22_reuse_equal_steps/results/C0__s*.json` | tune | tuning seeds | pass | PC CPU, craftax 1.7.0 |
| T043-RE2 | `docs/experiments/2026-12-22_reuse_equal_steps/results/RE2__s*.json` | tune | tuning seeds | pass | PC CPU, craftax 1.7.0; two rollouts, unchanged optimiser steps |

## TASK-041: one-step Dyna

Every file has `evaluator_commit` "unknown", an open finding of COMPLIANCE_AUDIT (section 6). The code hashes do match their commits.

| id | result files | role | evidence level | verdict | failing item or note |
|---|---|---|---|---|---|
| T041-C0 | `docs/experiments/2026-11-25_dyna_g12/results/S1/C0__s*.json` | tune | tuning seeds | fail | fails (6): evaluator commit unknown |
| T041-L1 | `docs/experiments/2026-11-25_dyna_g12/results/S1/L1__s*.json` | tune | tuning seeds | fail | fails (6): evaluator commit unknown |
| T041-L2 | `docs/experiments/2026-11-25_dyna_g12/results/S2/L2__s*.json` | tune | tuning seeds | fail | fails (6): evaluator commit unknown |
| T041-L3 | `docs/experiments/2026-11-25_dyna_g12/results/S3/L3__s*.json` | tune | tuning seeds | fail | fails (6): evaluator commit unknown |
| T041-L4 | `docs/experiments/2026-11-25_dyna_g12/results/S4/L4__s*.json` | tune | tuning seeds | fail | fails (6): evaluator commit unknown |
| T041-O1 | `docs/experiments/2026-11-25_dyna_g12/results/S1/O1__s*.json` | tune | oracle upper-bound control | fail | fails (6): evaluator commit unknown |
| T041-O2 | `docs/experiments/2026-11-25_dyna_g12/results/S2/O2__s*.json` | tune | oracle upper-bound control | fail | fails (6): evaluator commit unknown |
| T041-F_sim_sim | `docs/experiments/2026-11-25_dyna_g12/results/F/F_sim_sim__s*.json` | tune | oracle upper-bound control | fail | fails (6): evaluator commit unknown |
| T041-F_sim_model | `docs/experiments/2026-11-25_dyna_g12/results/F/F_sim_model__s*.json` | tune | oracle upper-bound control | fail | fails (6): evaluator commit unknown |
| T041-F_model_sim | `docs/experiments/2026-11-25_dyna_g12/results/F/F_model_sim__s*.json` | tune | oracle upper-bound control | fail | fails (6): evaluator commit unknown |
| T041-F_model_model | `docs/experiments/2026-11-25_dyna_g12/results/F/F_model_model__s*.json` | tune | oracle upper-bound control | fail | fails (6): evaluator commit unknown |
| T041-D | `docs/experiments/2026-11-25_dyna_g12/results/D/L1__s*.json` | diag | diagnostic | fail | fails (6): evaluator commit unknown |

## TASK-044: reward model with episode memory

| id | result files | role | evidence level | verdict | failing item or note |
|---|---|---|---|---|---|
| T044-C0 | `docs/experiments/2026-12-22_reward_memory/results/C0__s*.json` | tune | tuning seeds | pass | PC GPU |
| T044-Fsimv3 | `docs/experiments/2026-12-22_reward_memory/results/F_sim_modelv3__s*.json` | tune | oracle upper-bound control | pass | PC GPU; valid against T044-C0 only (see cmp-T044-T041) |
| T044-heads | `docs/experiments/2026-12-22_reward_memory/results/heads__s*.json` | diag | diagnostic | fail | fails (1): `seed_convention` is not stored, so `validate()` rejects the file |

## TASK-046: predictors and oracle limits

| id | result files | role | evidence level | verdict | failing item or note |
|---|---|---|---|---|---|
| T046-logs | `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E1/translog__s*.json` | diag | diagnostic | pass | T4; score of the logging policy |
| T046-W0 | `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E1/W0__s*.json` | diag | diagnostic | pass | T4 |
| T046-W1 | `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E1/W1__s*.json` | diag | diagnostic | pass | T4; one untuned setting |
| T046-W2 | `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E1/W2__s*.json` | diag | diagnostic | pass | T4; covers the last 30 % of the log and not iron; its optimiser settings have no dated amendment, but precede every score |
| T046-X0 | `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E1/X0__s*.json` | diag | diagnostic | fail | judged (5): PC CPU, while the E1 table it is read in is T4 |
| T046-X1 | `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E1/X1__s*.json` | diag | diagnostic | fail | judged (5): PC CPU, while the E1 table it is read in is T4 |
| T046-E2-C0 | `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E2/C0__s*.json` | tune | tuning seeds | pass | T4 |
| T046-E2-r1 | `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E2/r1__s*.json` | diag | oracle upper-bound control | pass | T4; imagined : real 1:1 |
| T046-E2-r2 | `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E2/r2__s*.json` | diag | oracle upper-bound control | pass | T4; imagined : real 2:1 |
| T046-E2-r4 | `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E2/r4__s*.json` | diag | oracle upper-bound control | pass | T4; imagined : real 4:1; the step from 2:1 is not resolved |
| T046-E3-adj-r2 | `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E3/adj_r2__s*.json` | diag | oracle upper-bound control | pass | T4; measured value only, for the verdict see cmp-E3-line |
| T046-E3-adj-r4 | `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E3/adj_r4__s*.json` | diag | oracle upper-bound control | pass | T4; measured value only, for the verdict see cmp-E3-line |
| T046-E3-view-r2 | `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E3/view_r2__s*.json` | diag | oracle upper-bound control | pass | T4; measured value only, for the verdict see cmp-E3-line |
| T046-E3-view-r4 | `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E3/view_r4__s*.json` | diag | oracle upper-bound control | pass | T4; measured value only, for the verdict see cmp-E3-line |
| T046-E5-simmap | `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E5/simmap__s*.json` | diag | oracle upper-bound control | pass | T4; the question it was run for is undecided |
| T046-E5-simvec | `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E5/simvec__s*.json` | diag | oracle upper-bound control | pass | T4; the question it was run for is undecided |

## TASK-047: off-policy recurrent Q-learner

| id | result files | role | evidence level | verdict | failing item or note |
|---|---|---|---|---|---|
| T047-C0 | `docs/experiments/2026-12-26_offpolicy_recurrent/results/S1/C0__s*.json` | tune | tuning seeds | pass | T4 |
| T047-Q1 | `docs/experiments/2026-12-26_offpolicy_recurrent/results/S1/Q1__s*.json` | tune | tuning seeds | pass | U 128, resets, auxiliary |
| T047-Q2 | `docs/experiments/2026-12-26_offpolicy_recurrent/results/S1/Q2__s*.json` | tune | tuning seeds | pass | U 32, resets, auxiliary; best of eight |
| T047-Q3 | `docs/experiments/2026-12-26_offpolicy_recurrent/results/S1/Q3__s*.json` | tune | tuning seeds | pass | U 128, auxiliary |
| T047-Q4 | `docs/experiments/2026-12-26_offpolicy_recurrent/results/S1/Q4__s*.json` | tune | tuning seeds | pass | U 128, resets |
| T047-Q5 | `docs/experiments/2026-12-26_offpolicy_recurrent/results/S1/Q5__s*.json` | tune | tuning seeds | pass | U 8, auxiliary |
| T047-Q6 | `docs/experiments/2026-12-26_offpolicy_recurrent/results/S1/Q6__s*.json` | tune | tuning seeds | pass | U 32, auxiliary |
| T047-Q7 | `docs/experiments/2026-12-26_offpolicy_recurrent/results/S1/Q7__s*.json` | tune | tuning seeds | pass | U 32, resets |
| T047-Q8 | `docs/experiments/2026-12-26_offpolicy_recurrent/results/S1/Q8__s*.json` | tune | tuning seeds | pass | U 32 |

## TASK-048: final gate block Z

T4, craftax 1.7.0, one commit (`f9158af4`), seeds 192-201 / 574-583, 10 per arm.

| id | result files | role | evidence level | verdict | failing item or note |
|---|---|---|---|---|---|
| T048-Z0 | `docs/experiments/2026-12-26_phase1_final/results/Z/Z0__s*.json` | final | gate block | pass | no gate; early baseline. Config equals the TASK-020 file, whose scores are not quotable |
| T048-Z1 | `docs/experiments/2026-12-26_phase1_final/results/Z/Z1__s*.json` | final | gate block | pass | G1.0, met |
| T048-Z2 | `docs/experiments/2026-12-26_phase1_final/results/Z/Z2__s*.json` | final | gate block | pass | G1.1, relation met. Third gate block of this arm: say so each time; whether G1.1 is closed is the owner's ruling |
| T048-Z3 | `docs/experiments/2026-12-26_phase1_final/results/Z/Z3__s*.json` | final | gate block | pass | G1.2, not met on reward |
| T048-Z4 | `docs/experiments/2026-12-26_phase1_final/results/Z/Z4__s*.json` | final | gate block | pass | no gate; Truck, for its values only, see cmp-Z-truck |

## TASK-048: predictors on 4 seeds (E1 extension)

`reward_pct` in these files is the score of the logging policy. The predictor scores are in `per_seed[].predictor_score`.

| id | result files | role | evidence level | verdict | failing item or note |
|---|---|---|---|---|---|
| T048-translog | `docs/experiments/2026-12-26_phase1_final/results/E1/translog__s*.json` | diag | diagnostic | pass | T4; logs of seeds 7402-7403, score of the logging policy |
| T048-W0 | `docs/experiments/2026-12-26_phase1_final/results/E1/W0__s*.json` | diag | diagnostic | pass | T4; seeds 7402-7403 |
| T048-W2 | `docs/experiments/2026-12-26_phase1_final/results/E1/W2__s*.json` | diag | diagnostic | pass | T4; seeds 7402-7403 |
| T048-X0 | `docs/experiments/2026-12-26_phase1_final/results/E1/X0__s*.json` | diag | diagnostic | pass | Kaggle CPU; all four seeds, replaces T046-X0 |
| T048-X1 | `docs/experiments/2026-12-26_phase1_final/results/E1/X1__s*.json` | diag | diagnostic | pass | Kaggle CPU; all four seeds, replaces T046-X1; relational features admissible by owner ruling of 2026-12-26 |

## TASK-048: reruns of TASK-041 and TASK-044

T4, craftax 1.7.0, no XLA flag. Every config equals the original file. Quote these values, not the old ones.

| id | result files | role | evidence level | verdict | failing item or note |
|---|---|---|---|---|---|
| T048-C0 | `docs/experiments/2026-12-26_phase1_final/results/RERUN/C0__s*.json` | tune | tuning seeds | pass | control of every row below, 4 seeds |
| T048-L1 | `docs/experiments/2026-12-26_phase1_final/results/RERUN/L1__s*.json` | tune | tuning seeds | pass | learned model v1, 4 seeds |
| T048-L2 | `docs/experiments/2026-12-26_phase1_final/results/RERUN/L2__s*.json` | tune | tuning seeds | pass | learned model v2, 4 seeds |
| T048-L3 | `docs/experiments/2026-12-26_phase1_final/results/RERUN/L3__s*.json` | tune | tuning seeds | pass | as L2, horizon 4, 4 seeds |
| T048-L4 | `docs/experiments/2026-12-26_phase1_final/results/RERUN/L4__s*.json` | tune | tuning seeds | pass | as L2, conditioned on the GRU state, 4 seeds |
| T048-O1 | `docs/experiments/2026-12-26_phase1_final/results/RERUN/O1__s*.json` | tune | oracle upper-bound control | pass | simulator as model, 1:1, 4 seeds |
| T048-O2 | `docs/experiments/2026-12-26_phase1_final/results/RERUN/O2__s*.json` | tune | oracle upper-bound control | pass | simulator as model, 2:1, 4 seeds |
| T048-F_sim_sim | `docs/experiments/2026-12-26_phase1_final/results/RERUN/F_sim_sim__s*.json` | tune | oracle upper-bound control | pass | horizon 1, simulator for all, 2 seeds |
| T048-F_sim_model | `docs/experiments/2026-12-26_phase1_final/results/RERUN/F_sim_model__s*.json` | tune | oracle upper-bound control | pass | horizon 1, learned reward, 2 seeds |
| T048-F_model_sim | `docs/experiments/2026-12-26_phase1_final/results/RERUN/F_model_sim__s*.json` | tune | oracle upper-bound control | pass | horizon 1, learned observation, 2 seeds |
| T048-F_model_model | `docs/experiments/2026-12-26_phase1_final/results/RERUN/F_model_model__s*.json` | tune | oracle upper-bound control | pass | horizon 1, both learned, 2 seeds |
| T048-F_sim_modelv3 | `docs/experiments/2026-12-26_phase1_final/results/RERUN/F_sim_modelv3__s*.json` | tune | oracle upper-bound control | pass | horizon 1, learned reward with episode memory, 2 seeds |

## Comparisons across arms or sets

| id | result files | role | evidence level | verdict | failing item or note |
|---|---|---|---|---|---|
| cmp-GRUTP-G4-A | `docs/experiments/2026-10-08_phase1_push/results/finalA/G4TP1__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalA/G4__s*.json` | final | gate block | pass | PC GPU |
| cmp-GRUTP-G4-T4 | `docs/experiments/2026-10-08_phase1_push/results/finalB/G4TP1__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalC/G4TP1__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalH/G4TP1__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalB/G4__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalC/G4__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalH/G4__s*.json` | final | gate block | pass | 30 seeds per arm on T4: use this for the effect of the auxiliary |
| cmp-GRUTP-G4-pooled | `docs/experiments/2026-10-08_phase1_push/results/finalA/G4TP1__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalB/G4TP1__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalC/G4TP1__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalH/G4TP1__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalA/G4__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalB/G4__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalC/G4__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalH/G4__s*.json` | final | gate block | fail | fails (5): block A is PC GPU, the others T4 (the +3.06 of TASK-025) |
| pool-GRUTP-T4 | `docs/experiments/2026-10-08_phase1_push/results/finalB/G4TP1__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalC/G4TP1__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalG/G4TP1__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalH/G4TP1__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalI/G4TP1__s*.json` | final | gate block | pass | 50 seeds on T4; descriptive, no gate is defined on a pool |
| pool-GRUTP-all | `docs/experiments/2026-10-08_phase1_push/results/finalA/G4TP1__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalB/G4TP1__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalC/G4TP1__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalF/G4TP1__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalG/G4TP1__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalH/G4TP1__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalI/G4TP1__s*.json` | final | gate block | fail | fails (5): blocks A and F are PC GPU (the 48.46 over 70 seeds) |
| pool-TP1h-T4 | `docs/experiments/2026-10-08_phase1_push/results/finalC/TP1h__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalG/TP1h__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalH/TP1h__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalI/TP1h__s*.json` | final | gate block | pass | 40 seeds on T4; descriptive |
| pool-TP1h-all | `docs/experiments/2026-10-08_phase1_push/results/finalC/TP1h__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalF/TP1h__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalG/TP1h__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalH/TP1h__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalI/TP1h__s*.json` | final | gate block | fail | fails (5): block F is PC GPU (the 49.36 over 50 seeds) |
| pool-G4-T4 | `docs/experiments/2026-10-08_phase1_push/results/finalB/G4__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalC/G4__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalE/G4__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalH/G4__s*.json` | final | gate block | pass | 40 seeds on T4; descriptive |
| pool-G4-all | `docs/experiments/2026-10-05_truck_scale_study/results/final/G4__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalA/G4__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalB/G4__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalC/G4__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalD/G4__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalE/G4__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalH/G4__s*.json` | final | gate block | fail | fails (5): PC GPU and T4 (the 45.31 over 80 seeds) |
| cmp-TP1h-GRUTP | `docs/experiments/2026-10-08_phase1_push/results/finalC/TP1h__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalF/TP1h__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalG/TP1h__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalH/TP1h__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalI/TP1h__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalC/G4TP1__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalF/G4TP1__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalG/G4TP1__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalH/G4TP1__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalI/G4TP1__s*.json` | final | gate block | fail | fails (5); judged (6): block F is PC GPU; P9, the Truck family had 56 tuning runs against 20 |
| cmp-TP1h-G4 | `docs/experiments/2026-10-08_phase1_push/results/finalC/TP1h__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalH/TP1h__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalC/G4__s*.json`, `docs/experiments/2026-10-08_phase1_push/results/finalH/G4__s*.json` | final | gate block | fail | judged (6): P9 as above |
| cmp-T026 | `docs/experiments/2026-10-19_phase1_g12_tuning/results/R1/*.json`, `docs/experiments/2026-10-19_phase1_g12_tuning/results/R3/*.json` | tune | tuning seeds | pass | one lane; each arm against R0 on the same seeds |
| cmp-T027-J | `docs/experiments/2026-10-22_sample_efficiency/results/finalJ/G_lp1__s*.json`, `docs/experiments/2026-10-22_sample_efficiency/results/finalJ/G4TP1__s*.json` | final | gate block | pass | paired, 10 seeds; the LP arm had more tuning than its control and still gains no reward |
| cmp-T027-J-rs0 | `docs/experiments/2026-10-22_sample_efficiency/results/finalJ/G_rs0_lp1__s*.json`, `docs/experiments/2026-10-22_sample_efficiency/results/finalJ/G_rs0_ent005_w512__s*.json`, `docs/experiments/2026-10-22_sample_efficiency/results/finalJ/G4TP1__s*.json` | final | gate block | fail | judged (6): P5 ruling open. Deviations section only, as contested |
| cmp-T027-R2 | `docs/experiments/2026-10-22_sample_efficiency/results/R2/*.json` | tune | tuning seeds | pass | paired, 4 seeds |
| cmp-T028-scaling | `docs/experiments/2026-10-25_data_scaling_reuse/results/S05M__s*.json`, `docs/experiments/2026-10-25_data_scaling_reuse/results/S1M__s*.json`, `docs/experiments/2026-10-25_data_scaling_reuse/results/S2M__s*.json`, `docs/experiments/2026-10-25_data_scaling_reuse/results/S5M__s*.json` | tune and diag | diagnostic | pass | one lane, same seeds |
| cmp-T028-reuse | `docs/experiments/2026-10-25_data_scaling_reuse/results/S1M__s*.json`, `docs/experiments/2026-10-25_data_scaling_reuse/results/RP2__s*.json`, `docs/experiments/2026-10-25_data_scaling_reuse/results/RP4e2__s*.json` | tune | tuning seeds | pass | paired; reuse and optimiser steps change together |
| cmp-T043 | `docs/experiments/2026-12-22_reuse_equal_steps/results/C0__s*.json`, `docs/experiments/2026-12-22_reuse_equal_steps/results/RE2__s*.json` | tune | tuning seeds | pass | paired, 4 seeds, PC CPU |
| cmp-T028-T043 | `docs/experiments/2026-10-25_data_scaling_reuse/results/S1M__s*.json`, `docs/experiments/2026-10-25_data_scaling_reuse/results/RP2__s*.json`, `docs/experiments/2026-12-22_reuse_equal_steps/results/C0__s*.json`, `docs/experiments/2026-12-22_reuse_equal_steps/results/RE2__s*.json` | tune | tuning seeds | fail | fails (5): T4 with craftax 1.6.1 against PC CPU with 1.7.0 |
| cmp-T041 | `docs/experiments/2026-11-25_dyna_g12/results/S1/*.json`, `docs/experiments/2026-11-25_dyna_g12/results/S2/*.json`, `docs/experiments/2026-11-25_dyna_g12/results/S3/*.json`, `docs/experiments/2026-11-25_dyna_g12/results/S4/*.json`, `docs/experiments/2026-11-25_dyna_g12/results/F/*.json` | tune | oracle upper-bound control | fail | fails (6): every TASK-041 row fails |
| cmp-T044 | `docs/experiments/2026-12-22_reward_memory/results/F_sim_modelv3__s*.json`, `docs/experiments/2026-12-22_reward_memory/results/C0__s*.json` | tune | oracle upper-bound control | pass | paired, 2 seeds, PC GPU, same XLA flags |
| cmp-T044-T041 | `docs/experiments/2026-12-22_reward_memory/results/F_sim_modelv3__s*.json`, `docs/experiments/2026-11-25_dyna_g12/results/F/*.json` | tune | oracle upper-bound control | fail | fails (6): the other factorial cells are TASK-041 |
| cmp-E1-W | `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E1/W0__s*.json`, `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E1/W1__s*.json`, `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E1/W2__s*.json` | diag | diagnostic | pass | one lane, same logs |
| cmp-E1-all | `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E1/W0__s*.json`, `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E1/W1__s*.json`, `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E1/W2__s*.json`, `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E1/X0__s*.json`, `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E1/X1__s*.json` | diag | diagnostic | fail | fails (5): trees on the PC CPU, networks on T4 |
| cmp-E2 | `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E2/C0__s*.json`, `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E2/r1__s*.json`, `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E2/r2__s*.json`, `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E2/r4__s*.json` | tune and diag | oracle upper-bound control | pass | paired, 4 seeds, T4; favours the oracle by extra optimiser steps |
| cmp-E3-E2 | `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E2/C0__s*.json`, `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E2/r2__s*.json`, `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E2/r4__s*.json`, `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E3/adj_r2__s*.json`, `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E3/adj_r4__s*.json`, `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E3/view_r2__s*.json`, `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E3/view_r4__s*.json` | tune and diag | oracle upper-bound control | pass | paired differences on one lane; the cause of the loss is not shown |
| cmp-E3-line | `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E3/*.json` | diag | oracle upper-bound control | fail | judged (6): NO-GO against the fixed line 56.5. RELIABILITY (TASK-046) names a possible lane offset of oracle arms as the main open doubt; three of four means would pass with it |
| cmp-r1-Fsimsim | `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E2/r1__s*.json`, `docs/experiments/2026-11-25_dyna_g12/results/F/F_sim_sim__s*.json` | tune and diag | oracle upper-bound control | fail | fails (5)(6): T4 against PC GPU, and T041-F_sim_sim fails |
| cmp-E5 | `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E5/simmap__s*.json`, `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E5/simvec__s*.json`, `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E2/r1__s*.json`, `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E2/C0__s*.json` | tune and diag | oracle upper-bound control | pass | 2 seeds, seeds 7400-7401 of E2; only "undecided" follows |
| cmp-T047 | `docs/experiments/2026-12-26_offpolicy_recurrent/results/S1/*.json` | tune | tuning seeds | pass | paired, 2 seeds, T4; unequal tuning is disclosed and works against the Q-learner |
| cmp-controls | `docs/experiments/2026-10-08_phase1_push/results/finalI/G4TP1__s*.json`, `docs/experiments/2026-10-22_sample_efficiency/results/finalJ/G4TP1__s*.json`, `docs/experiments/2026-10-25_data_scaling_reuse/results/S1M__s*.json`, `docs/experiments/2026-12-22_reuse_equal_steps/results/C0__s*.json`, `docs/experiments/2026-12-22_reward_memory/results/C0__s*.json`, `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E2/C0__s*.json`, `docs/experiments/2026-12-26_offpolicy_recurrent/results/S1/C0__s*.json` | final and tune | tuning seeds | fail | fails (5): GRU-TP controls of seven experiments, two craftax versions, three kinds of device |
| cmp-Z-recipe | `docs/experiments/2026-12-26_phase1_final/results/Z/Z1__s*.json`, `docs/experiments/2026-12-26_phase1_final/results/Z/Z0__s*.json` | final | gate block | pass | paired, 10 seeds. Network, recipe and tuning effort differ together: a joint difference of two baselines, attributed to none of them |
| cmp-Z-tp | `docs/experiments/2026-12-26_phase1_final/results/Z/Z2__s*.json`, `docs/experiments/2026-12-26_phase1_final/results/Z/Z1__s*.json` | final | gate block | pass | paired, 10 seeds; same config, only the auxiliary differs. No line was registered |
| cmp-Z-lp | `docs/experiments/2026-12-26_phase1_final/results/Z/Z3__s*.json`, `docs/experiments/2026-12-26_phase1_final/results/Z/Z2__s*.json` | final | gate block | pass | paired, 10 seeds; same config, only the latent prediction differs. It had more tuning and still gains no reward; the score difference is a lead, not a result |
| cmp-Z-truck | `docs/experiments/2026-12-26_phase1_final/results/Z/Z4__s*.json`, `docs/experiments/2026-12-26_phase1_final/results/Z/Z2__s*.json` | final | gate block | fail | judged (6): P9, as cmp-TP1h-GRUTP. The values of both arms may stand in one table, without a difference or a conclusion |
| cmp-E1-4seeds | `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E1/W0__s*.json`, `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E1/W2__s*.json`, `docs/experiments/2026-12-26_phase1_final/results/E1/W0__s*.json`, `docs/experiments/2026-12-26_phase1_final/results/E1/W2__s*.json`, `docs/experiments/2026-12-26_phase1_final/results/E1/X0__s*.json`, `docs/experiments/2026-12-26_phase1_final/results/E1/X1__s*.json` | diag | diagnostic | pass | 4 seeds, same logs per seed. Kaggle: networks on T4, trees on CPU as registered; the trees give identical scores on the PC, so their machine does not matter. Seeds 7400-7401 were known before the extension |
| cmp-R-learned | `docs/experiments/2026-12-26_phase1_final/results/RERUN/C0__s*.json`, `docs/experiments/2026-12-26_phase1_final/results/RERUN/L1__s*.json`, `docs/experiments/2026-12-26_phase1_final/results/RERUN/L2__s*.json`, `docs/experiments/2026-12-26_phase1_final/results/RERUN/L3__s*.json`, `docs/experiments/2026-12-26_phase1_final/results/RERUN/L4__s*.json` | tune | tuning seeds | pass | paired with the rerun C0, 4 seeds |
| cmp-R-oracle | `docs/experiments/2026-12-26_phase1_final/results/RERUN/C0__s*.json`, `docs/experiments/2026-12-26_phase1_final/results/RERUN/O1__s*.json`, `docs/experiments/2026-12-26_phase1_final/results/RERUN/O2__s*.json` | tune | oracle upper-bound control | pass | paired with the rerun C0, 4 seeds |
| cmp-R-factorial | `docs/experiments/2026-12-26_phase1_final/results/RERUN/C0__s*.json`, `docs/experiments/2026-12-26_phase1_final/results/RERUN/F_sim_sim__s*.json`, `docs/experiments/2026-12-26_phase1_final/results/RERUN/F_sim_model__s*.json`, `docs/experiments/2026-12-26_phase1_final/results/RERUN/F_model_sim__s*.json`, `docs/experiments/2026-12-26_phase1_final/results/RERUN/F_model_model__s*.json` | tune | oracle upper-bound control | pass | paired, 2 seeds (7100-7101 of C0): suggestive only |
| cmp-R-memory | `docs/experiments/2026-12-26_phase1_final/results/RERUN/C0__s*.json`, `docs/experiments/2026-12-26_phase1_final/results/RERUN/F_sim_modelv3__s*.json`, `docs/experiments/2026-12-26_phase1_final/results/RERUN/F_sim_model__s*.json`, `docs/experiments/2026-12-26_phase1_final/results/RERUN/F_sim_sim__s*.json` | tune | oracle upper-bound control | pass | paired, 2 seeds (7100-7101 of C0): suggestive only |
| cmp-R-r1-Fsimsim | `docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E2/r1__s*.json`, `docs/experiments/2026-12-26_phase1_final/results/RERUN/F_sim_sim__s*.json` | tune and diag | oracle upper-bound control | pass | horizon-1 oracle on two seed sets, one lane; unpaired, 4 against 2 seeds |

## Listings that are not comparisons

These may be shown side by side. No difference, pool or conclusion may be drawn from them, so they have no row.

* **Earlier gate attempts next to block Z.** The earlier blocks ran with craftax 1.6.1 (jax 0.10.2 on the PC GPU or 0.11.1 on T4), block Z with 1.7.0 (jax 0.12.1). Each block stands on its own row and its own gate reading. All attempts of an arm must be listed, block A of GRU-TP (failed) first.
* **Old and new values of the reruns** (RESULTS_RERUN.md). Another GPU, partly another XLA flag, and the old files fail item 6. The paper takes the new values; that old values existed and where they are listed belongs in the deviations section.
* **The lane question.** Its PC half consists of TASK-041 files, which fail. The paper may say that the registered check ended "not resolved", without the PC numbers.

## Judgement calls of c1

* **The two rerun kernels were built from different commits** (`t048-r1` from `c8761cc0`, `t048-r2` from `20858fac`), although amendment 1 asks for one. The rows pass: `src/`, `scripts/` and `code_sha256` are identical in both, the commits between them add
  only results and reports, and image and packages are the same. It is a departure from the registration and **must be named in the deviations section**.
* **`cmp-Z-recipe` passes as a joint difference only.** Both arms are baselines, no method is claimed, and the open P9 finding concerns Truck. "Skip connections help" or "the recipe helps" does not follow.
* **`cmp-Z-tp` and `cmp-Z-lp` pass** by the same reasoning as `cmp-GRUTP-G4-T4` and `cmp-T027-J`: inside each pair the training config is identical.
* **`cmp-Z-truck` fails** by the same reasoning as `cmp-TP1h-GRUTP`. New seeds do not repair unequal tuning. That Truck scores lower here in spite of more tuning does not turn it into a fair test.
* **`cmp-E1-4seeds` spans two code versions for W0 and W2.** Read: between them the runners gained only the saving of parameters, the scorer changed one label, and the loss of W0 was moved into a function with the same formulas. Settings are equal in all files.
* **Reading of failures:** every kernel log shows each run once with exit code 0. That no other kernel version was started rests on the run logs; Kaggle was not queried.
* **Source of Z0:** its config was compared once with the pulled TASK-020 file (equal). The script skips this one comparison while that file is an LFS pointer.

### Errors in reports (not corrected here)

* `results/RERUN/RUNLOG_1.md` and `RESULTS_RERUN.md` do not say that `t048-r1` came from another commit than `t048-r2`. `RUNLOG_2.md` states the requirement for the kernel that then missed it.
* `RESULTS.md` (block Z), "Tuning effort was not equal", lists the budgets of Z0 to Z3 and leaves out Z4: Truck had 56 tuning runs against 20 for the GRU arms in TASK-025, and 165 against 30 in TASK-024. The table "Paired differences" shows Z4 - Z2 without this.

## Judgement calls of a4

* **Block B of GRU-TP passes.** Its config was fixed on tuning seeds and the block was registered (TASK-025, amendment 2). After it the arm was promoted to a gate candidate, so block B is a replication and not gate evidence. Leaving it out would hide a block.
* **TP1h passes per block.** It was added after block B, but its config was fixed before and it was scored on fresh seeds only. Only its comparisons with the GRU arms fail (P9).
* **Comparison with the paper reference** (Dedieu et al. 2025) can never satisfy item 5: other code, image observation. It is outside the item and needs the source id and the caveat each time (P12).
* **E3 is split.** The open doubt concerns the absolute level of oracle arms on the T4, and the verdict compares exactly that level with a fixed line. Differences on one lane do not use the line.
  That the project decided NO-GO on this rule is history and can be told as such; "the oracle cannot reach 56.5" cannot.
* **TASK-044 `F_sim_modelv3` passes on its own files** and against the control of the same lane. It is rerun because its use in the paper is next to the TASK-041 factorial.
* **W2 passes** although RELIABILITY notes that its optimiser settings have no dated amendment. The audit shows that they precede every score, so nothing is left to close. The same holds for the one early printout of an untrained W0.
* **X0 and X1 of TASK-046 fail** although their files are complete: they are only read in the E1 table, against networks run on Kaggle. T048-X0 and T048-X1 replace them.
* **The wrong G1.1 sentence** in `2026-10-05_truck_scale_study/RESULTS.md` (section 4) and missing source ids in older reports are findings about documents. Quote the files, not those texts.
* **TASK-043 and TASK-044 have no independent audit.** For them item 6 rests on this check: metrics recomputed, code hash matched, and the stored configs of compared arms differ only in the registered factor.

## Where the commands are

`run_epa_mini.py` and `run_epa_rq.py` store every setting that enters a run (`arm_key`, `arm_kwargs`, `config`, seeds, role, protocol), so the command follows from the file.

| set | command source |
|---|---|
| TASK-024, 025, 026 | drivers `run_truck_scale_sweep.py`, `run_baseline_warmup_check.py`, `run_t025_sweep.py`, `run_t026_cpu_sweep.py` at the recorded commit |
| TASK-027, 028 | `kaggle_t025.py` at the recorded commit; the README of each experiment lists the arms |
| TASK-041, 044 | result files (`config.dyna_kwargs`, `provenance.xla_flags`) |
| TASK-043 | README, section Execution |
| TASK-046 | `E1_jobs`, `E2_jobs`, `E3_jobs`, `E5_jobs`, `results/E1/jobs*.json`; trees: E1_TREES.md, section Settings |
| TASK-047 | `jobs/` |
| TASK-048 | `jobs/t048-*.json`; the trees use `t048-e1x-s<seed>.json` under the kernel name `t048-trees-s<seed>` |

## Not covered

No row, therefore not quotable: the Truck arms E1, S2, S3, X1, X5 and TP1 of TASK-024/025, everything before TASK-024, the screening stages of TASK-024/025, the 2M-4M runs of TASK-026 (T028-S2M and T028-S5M cover that question),
TASK-027 R7, and the smoke runs of TASK-047 and TASK-048. The checks do not repeat a run: they show that a file fits its code and its rates, not that a GPU produced it.
