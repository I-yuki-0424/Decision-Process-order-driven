# Phase-1 rule and leak audit (plan "Phase 1 recovery (rev. 3)", task t3, 2026-12-22)

Scope: the EP-A code path at commit e8649ad and every Phase-1 result file, against roadmap rules P1-P12 and EP-A in `docs/core/MASTER_GUIDANCE.xml`.
Method: code reading, `scripts/audit_phase1_results.py` (its output is `audit_report.json` here), and separate recomputation from the result files.
No training or evaluation was run (no jax on this VPS). No code or result file was changed. Paper values: refs `MFRL_4M_reimpl` (47.40 / 10.71)
and `MFRL_best` (55.49 / 16.77), Dedieu et al. 2025 Table 1, no caveat ids; both used image observations, our runs use the 1345-d symbolic one.

## 1. Bottom line

* **No answer leak, no oracle use and no fabricated number was found in the evidence for G1.0 and G1.1.** G1.2 is not claimed by anyone.
* **The G1.1 pass of GRU-TP (block I) is reproduced from its files** and was committed as a gate block before its results. It is the second gate attempt,
  registered after 5 of 6 earlier blocks had met the relation. Whether it closes G1.1 is still the operator's decision.
* **Violations found, none of them in the G1.0 / G1.1 gate numbers:**
  1. **P5 labelling:** 72 TASK-027 tuning files trained with a changed reward (`rew_small` != 1) carry the plain label `EP-A-tuning`.
  2. **P9:** Truck got far more tuning than the baseline (165 vs 30 jobs in TASK-024, 56 vs 20 in TASK-025). This affects "Truck beats the baseline".
  3. **P8:** the TASK-017 Truck / CNN-GRU arms were designed after seeing results on the same evaluation seeds. Their claim was already withdrawn.
  4. **P12 (form only):** three result documents quote the gate values without the source id.
* **New finding, needs a decision before any final block: the PC lane and all earlier runs use different environments.** craftax 1.7.0 (PC) changes mob
  dynamics and the symbolic observation relative to 1.6.1 (section 5).

## 2. Verdict per rule

`H` = `src/pipeline/epa_harness.py`, `D` = `src/pipeline/epa_dyna.py`, `R` = `scripts/run_epa_mini.py`, `Pol` = `src/model/epa_policies.py`,
`Ad` = `src/environment/craftax_env_adapter.py`.

| rule | verdict | evidence |
|---|---|---|
| P1 no fabricated metrics | **clean** | Metrics come only from the evaluation rollout (H:119-134, H:328-334). All 970 audited files reproduce reward, score, mean and SE from the stored rates, and all rates are whole episode counts. Two record fields are constants, not measurements: `env_steps_auxiliary=0` (H:412, true for every non-oracle arm by code reading) and `gate_id=None` (H:409, reporting gap). |
| P2 no untrained weights | **clean** | `evaluate` gets the parameters returned by `train` (R:155-156). The only untrained result, `output/phase1/reference`, says so in its protocol label. Checkpoints of the gate runs were not kept, so they cannot be re-evaluated. |
| P3 no simulator at decision time | **clean** | The policy reads only `(params, carry, obs)` (H:105, H:184); the GRU carry is built from its own past (Pol:277-292). `--dyna learned` calls `model_sample` only (D:322-324); `env_step` in imagination is reached only for oracle / hybrid (D:315-321). Those need an `oracle` protocol label, cannot be `final` (R:134-135) and write `gate_eligible=false` (R:185-187); all 16 such files do. `epa_diagnostics.py` reads simulator state after training only. ChunkPPO files all use `arm=ignore, delta=0`. |
| P4 executed transitions only | **clean** | TP and LP use the PPO batch: executed action, its next observation and reward, with episode ends masked (Pol:124-132, Pol:146-162, H:249-256). The Dyna model trains on a ring buffer of real rollouts (D:270-293). Replay stores executed rollouts only (`epa_replay.py:76-80`). |
| P5 no game knowledge / reward shaping | **clean for G1.0 / G1.1 evidence; violation in labelling elsewhere** | Gate runs use the environment reward (their code has no `rew_small`). The hand-written effects table (Ad:78) is not imported by the EP-A path. The Dyna model hard-codes the observation format and a reward range (D:30-34), not game effects. **Violation:** 72 TASK-027 files (section 6). The 30 contested finals are labelled correctly. R has no guard: `--rew-small 0 --protocol EP-A --role final` is accepted. |
| P6 no pre-fix / quarantined results | **clean** | Every audited file was made after fix 5f5db96 (2026-09-28). `masked_achievements` and `calculate_crafter_score` are identical at the 16 result commits checked and at HEAD. No Phase-1 gate claim uses the quarantined files. |
| P7 no protocol mixing | **clean** | No EP-B number appears beside a paper number in the Phase-1 result documents. `reward_pct` is computed from achievements, not return (H:91-96). Runs above 1M steps are labelled `diag-*`. |
| P8 no selection on evaluation seeds | **clean for block I; violation in TASK-017** | Tuning seeds >= 1000, finals < 1000 (R:119-122), confirmed in all files. Train and evaluation key streams differ (H:330). `--eval-at` results never reach training (R:51-70). All seeds are listed. **TASK-017:** Truck and CNN-GRU were designed after 1M-step results on seeds 0-9 and then scored on seeds 0-9. |
| P9 equal effort | **violation for "Truck beats the baseline"; not applicable to the G1.1 number** | Tuning seed-runs, Truck vs GRU: TASK-020 32 / 34, TASK-023 18 / 30, TASK-024 **165 / 30**, TASK-025 **56 / 20**. Disclosed in the documents, but the rule asks for equality. G1.1 compares GRU-TP, which had the smaller effort, with a paper value. |
| P10 every step counted | **clean** | `env_steps_total = updates x envs x steps` (H:148-150). Gate runs: 244 x 64 x 64 = 999,424. Oracle / hybrid files record their simulator steps as auxiliary (901,120 or 1,802,240). No EP-A file exceeds 1,000,000. |
| P11 params_total complete | **clean** | Recomputed by hand from the layer shapes: G4 1,012,884; GRU-TP 1,254,358 (TP head 241,474 included); Dyna model v1 1,236,605, v2 1,244,572, conditioned v2 1,261,020, all added at R:159 and matching the files. |
| P12 source and caveat ids | **violation (form only)** | `2026-10-04_truck_recipe_plan/RESULTS_2026-10-05.md`, `2026-10-05_truck_scale_study/RESULTS.md` (both gates) and `2026-10-08_phase1_push/RESULTS.md` (G1.2 value) give no source id. The values are right. The image / symbolic difference is not stated in the last two. |

### EP-A items

| item | result |
|---|---|
| metric_check | Pass. `reward_pct` = distinct achievements / 22 x 100 per episode, averaged (H:93-95). `score_pct` = exp(mean ln(1 + s_i)) - 1 with s_i in percent (Ad:57-59). An achievement earned on the death tick is not counted, which can only lower our numbers. |
| environment | Default parameters, 10,000-step limit (H:35-37), confirmed in the craftax 1.6.1 source (`max_timesteps = 10000`). Its 1345-d observation holds map, mobs, inventory, vitals, direction, light and sleep; no achievement flags or hidden state. |
| evaluation | Sampled policy (H:106), first episode only (H:108-110), 256 fresh environments, final parameters. The evaluation functions are identical at the 16 result commits checked and at HEAD. 0 censored episodes. |
| final runs refuse a dirty tree | Yes in R:126-128 and in the sweep drivers. `scripts/run_epa_chunkppo.py` has no such check and records no provenance. Finals from before TASK-022 (seeds 0-9 and 42-51) carry no dirty flag. |

## 3. Result-file audit

| run | result |
|---|---|
| Required: `output/phase1` + `2026-11-25_dyna_g12/results` | **exit 0, no integrity error.** 970 files audited, 51 skipped. Provenance: 24 `code_absent`, 37 `no_eval_commit` (all TASK-041), 250 `no_versions` (before TASK-022). |
| Extra (not in `audit_report.json`): `results/` of 2026-10-19, 2026-10-22, 2026-10-25 | **exit 1**, 282 files, one error: `duplicate`, RP4 seeds 7000 and 7002. |

* **Exit 0 does not cover everything.** 32 of the 51 skipped files are TASK-026 results (`output/phase1/g12_t026`) whose LFS objects are missing from the
  Hugging Face remote (404; 70 objects with their logs). The script skips unreadable files without failing. All 32 JSONs have a copy in
  `docs/experiments/2026-10-19_phase1_g12_tuning/results/` whose SHA-256 equals the LFS object id, and those copies passed the extra run. The 38 logs have no verified copy.
* **The duplicate is not a copied result.** Both RP4 runs diverged to NaN losses and scored 0. Their curves and episode lengths differ, and
  the TASK-028 results disclose the failure. The mean of 15.64 includes these two failed runs and should not be quoted as an arm result.
* **Code identity:** I recomputed `code_sha256` from git for every file that records one. All match their recorded commit except 25 TASK-025 screening files
  that name 98e89476 with a dirty tree. Those 25 hashes equal committed code: 17 match 8e66895 and 8 match f6294ac. So their code is known; only the recorded commit is wrong.
* **Reproducibility:** the same arm, config and seed differ by up to 9.1 reward in early Truck / CNN-GRU runs and up to 3.4 in TASK-027. Runs are not repeatable bit for bit.

## 4. G1.1 evidence chain (GRU-TP, block I)

| check | result |
|---|---|
| numbers | 48.72 +- 0.36 reward, 18.82 +- 0.58 score. Mean - 2 SE = 48.006 and 17.669, above 47.40 and 10.71. params_total 1,254,358 <= 4.0M. |
| seeds | Train 162-171, test 544-553. No other audited result file uses either set. |
| registered first | Amendment 9 is commit eabe82a (2026-10-10 06:44:09 JST). All 20 block-I files record that commit, a clean tree and a matching code hash. GRU-TP results were committed at 07:29:46; 4,885 s of job time fits in that gap on two GPUs. Kaggle's own timestamps were not checked. |
| config unchanged | One identical config and arm setting in all 70 GRU-TP finals, fixed in amendment 2. |
| all blocks disclosed | All 26 TASK-025 arm-blocks recomputed; every one matches the table in RESULTS.md with 10 seeds each. No final file was deleted from `push_t025` in any branch. |
| GRU-TP blocks, reward - 2 SE | A **47.377 (fail)**, B 47.482, C 47.654, F 47.691, G 47.523, H 47.824, I 48.006. Pooled over 70 seeds: 48.46 +- 0.15. |

Limits of this evidence:
* It is a repeated test: the first gate block failed by 0.02, and block I was added once the arm was known to pass usually. The pooled 70-seed result makes a lucky pass unlikely, but the roadmap has no rule for a second attempt.
* The comparison crosses modalities (symbolic against image). EP-A allows this, but it should be stated next to the claim.
* G1.0 also holds: G4 45.42 +- 0.30 / 15.48 +- 0.27 over 20 seeds, against 42.7 / 9.6.

## 5. Environment version difference (new)

TASK-041 and the current PC lane use craftax 1.7.0. Every other file that records versions uses 1.6.1. I compared the two published packages:
* **Mob dynamics** (`craftax_classic/game_logic.py:92,125,158`): in 1.6.1, using "do" sets each mob's active flag to `health > 0`, which can bring despawned zombies, cows and skeletons back. 1.7.0 fixes this.
* **Observation** (`craftax_classic/renderer.py:38`): in 1.6.1 an inactive or off-screen mob can erase a visible mob from the map. 1.7.0 fixes this.

Consequences:
* TASK-041 comparisons are valid among themselves (its control was re-run on 1.7.0). They should not be compared directly with earlier blocks. The control's 48.76 is close to the earlier 48.46, but four seeds cannot show the versions are equivalent.
* A final block must use one version for every arm, and G1.0 / G1.1 were measured on 1.6.1. `requirements.txt` does not pin craftax.
* Runs before TASK-022 record no version, so theirs cannot be verified.

## 6. Ineligible or unreliable result sets

| result set | status | reason |
|---|---|---|
| TASK-017 `tf_gru`, `cnn_gru` finals (`final_1000k_derived`, `final_100k_derived`, copies in `*_all`) | unreliable | P8; learning rate chosen from unidentified code; Truck did not replicate (39.19 then 34.19) |
| `tune_1000k_derived` (6), `tune_1000k_derived3` (2), `tune_100k/tf_sc*` (4), `tune_100k_explore/tf_aux*` (4) | unreliable | `code_absent`: made by uncommitted code, no hash recorded |
| `push_t025/K/TP1*`, `TP03*` (8) | usable for screening, wrong commit recorded | flagged `code_absent`, but the hash identifies commit 8e66895 |
| other `push_t025/K` and `Kkag` files naming 98e89476 with a mismatched hash (17) | usable for screening, wrong commit recorded | code identified by hash (section 3) |
| TASK-027 R1 (8), R3 (24), R4 (24), R5 (4), R6 (12): `rew_small` != 1 | **ineligible, mislabelled** | P5: changed training reward under the label `EP-A-tuning` |
| TASK-027 R7 (16), final J contested arms (20), final K (10) | ineligible, correctly labelled | P5: changed training reward |
| TASK-041 O1, O2 (8) and F (8) | ineligible, correctly labelled | P3: oracle / hybrid controls |
| TASK-041 learned arms, control and diagnostic D (21) | not gate evidence | tuning / diagnostic seeds; craftax 1.7.0; evaluator commit unknown, though the code hash matches |
| TASK-026 D2M / D3M / D4M (6), TASK-028 S2M / S5M (8) | ineligible, correctly labelled | more than 1M steps |
| TASK-028 RP4 (4) | unreliable | two of four runs diverged |
| all `EP-A-mini` and `EP-A-partial` files, `reference` | not gate evidence | 100k-step budget, tuning runs, or untrained policy |
| finals before TASK-022 (seeds 0-9 and 42-51) | weak provenance | no dirty flag, code hash or versions |

## 7. Defects to fix (not fixed here)

1. `run_epa_mini.py`: reject `--rew-small` != 1 unless the protocol label says P5-contested.
2. `run_epa_mini.py`: for `--role final --protocol EP-A`, enforce at most 1M steps, at least 256 evaluation environments and 10 seeds.
3. `epa_dyna.py:244-259`: the Dyna rollout ignores `rew_small`, yet the file would record it. The imagined update also ignores `ent_final` (D:340). No existing file is affected.
4. `epa_harness.py:409`: `gate_id` is always null, so no gate file names its gate as `<reporting>` requires.
5. `audit_phase1_results.py`: fail on unreadable or LFS-pointer files, check `rew_small` against the label, and compare `code_sha256` with git.
6. `mlflow_ingest.py:217`: `gate_eligible` depends only on the label `EP-A`, so the unreliable TASK-017 finals are tagged eligible.
7. `run_epa_chunkppo.py`: add provenance and the dirty-tree check.
8. Pin craftax in `requirements.txt` and on both compute lanes.
9. Upload the 70 missing LFS objects, or replace the 32 JSON pointers with the verified copies.
10. `2026-10-05_truck_scale_study/RESULTS.md:47` still says "Block 1 alone passed" G1.1. By the roadmap relation it failed (45.53 < 47.40).

## 8. Cannot verify

* That the runs really executed on the recorded machines and dates: this rests on the recorded commit, code hash and logs, not on Kaggle's records.
* The gate scores by re-running: no checkpoints were kept and nothing was executed here.
* The environment version and working-tree state of runs before TASK-022.
