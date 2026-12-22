# Deletion manifest: unreliable and ineligible result files (2026-12-22)

Plan "Phase 1 recovery (rev. 3)", task t5, on the owner's request. 217 tracked files under `output/` removed with `git rm`.

Recovery: nothing was destroyed. Every file stays in git history (check out any commit before this deletion) and its content stays on the LFS remote
(`git lfs pull -I '<path>'` at that commit). No LFS object was deleted and no history rewritten.

Criteria: **A** = score made before the 2026-09-29 auto-reset / eval-protocol fixes and never regenerated (roadmap P6), or superseded by a re-evaluation;
**B** = Phase-1 run made from uncommitted code (`code_absent`); **C** = TASK-017 `tf_gru` / `cnn_gru` finals whose claim TASK-20261004-022 ruled unreliable.

## Deleted

| path | files | criterion | evidence |
|---|---|---|---|
| `output/experiments/2026-09-25_convergence/kaggle/` (whole directory) | 7 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; 3 tags, no local checkpoint, no .v2 |
| `output/experiments/2026-09-25_idea6/stageB_kaggle/` (whole directory) | 8 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; 4 tags, no .v2 |
| `output/experiments/2026-09-26_rerun/kaggle_mdp/` (whole directory) | 36 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; 18 tags, no .v2 |
| `output/experiments/2026-09-27_passive_wm_v2/stageB_act/*.result.json` | 2 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; one of the 30 passive_wm_v2 result files (no Stage-B checkpoint) |
| `output/experiments/2026-09-27_passive_wm_v2/stageB_budget/*.result.json` | 8 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; one of the 30 passive_wm_v2 result files (no Stage-B checkpoint) |
| `output/experiments/2026-09-27_passive_wm_v2/stageB_kaggle_wm/*.result.json` | 8 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; one of the 30 passive_wm_v2 result files (no Stage-B checkpoint) |
| `output/experiments/2026-09-27_passive_wm_v2/stageB_local/*.result.json` | 4 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; one of the 30 passive_wm_v2 result files (no Stage-B checkpoint) |
| `output/experiments/2026-09-27_passive_wm_v2/stageB_wm/*.result.json` | 8 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; one of the 30 passive_wm_v2 result files (no Stage-B checkpoint) |
| `output/experiments/2026-09-25_convergence/local/mdp_branch__reinforce_normlogits.result.json` | 1 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; superseded by the sibling `.result.v2.json` (experiments/reeval_v2_summary.json) |
| `output/experiments/2026-09-25_convergence/local/transformer_branch__argmax_legacy.result.json` | 1 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; superseded by the sibling `.result.v2.json` (experiments/reeval_v2_summary.json) |
| `output/experiments/2026-09-25_convergence/local/transformer_branch__reinforce.result.json` | 1 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; superseded by the sibling `.result.v2.json` (experiments/reeval_v2_summary.json) |
| `output/experiments/2026-09-25_convergence/local/variant_5_1__reinforce_normlogits.result.json` | 1 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; superseded by the sibling `.result.v2.json` (experiments/reeval_v2_summary.json) |
| `output/experiments/2026-09-25_convergence/local/variant_5_2__argmax_legacy.result.json` | 1 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; superseded by the sibling `.result.v2.json` (experiments/reeval_v2_summary.json) |
| `output/experiments/2026-09-25_convergence/local/variant_5_2__reinforce.result.json` | 1 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; superseded by the sibling `.result.v2.json` (experiments/reeval_v2_summary.json) |
| `output/experiments/2026-09-25_convergence/local/variant_5_3__reinforce.result.json` | 1 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; superseded by the sibling `.result.v2.json` (experiments/reeval_v2_summary.json) |
| `output/experiments/2026-09-25_convergence/local/variant_5_4__reinforce_normlogits.result.json` | 1 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; superseded by the sibling `.result.v2.json` (experiments/reeval_v2_summary.json) |
| `output/experiments/2026-09-25_idea6/smokeB/transformer_branch__base__s0.result.json` | 1 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; superseded by the sibling `.result.v2.json` (experiments/reeval_v2_summary.json) |
| `output/experiments/2026-09-25_idea6/smokeB/transformer_branch__wm_hn__s0.result.json` | 1 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; superseded by the sibling `.result.v2.json` (experiments/reeval_v2_summary.json) |
| `output/experiments/2026-09-25_idea6/stageB_local/transformer_branch__base__s0.result.json` | 1 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; superseded by the sibling `.result.v2.json` (experiments/reeval_v2_summary.json) |
| `output/experiments/2026-09-25_idea6/stageB_local/transformer_branch__base__s1.result.json` | 1 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; superseded by the sibling `.result.v2.json` (experiments/reeval_v2_summary.json) |
| `output/experiments/2026-09-25_idea6/stageB_local/transformer_branch__wm_hn__s0.result.json` | 1 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; superseded by the sibling `.result.v2.json` (experiments/reeval_v2_summary.json) |
| `output/experiments/2026-09-25_idea6/stageB_local/transformer_branch__wm_hn__s1.result.json` | 1 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; superseded by the sibling `.result.v2.json` (experiments/reeval_v2_summary.json) |
| `output/experiments/2026-09-26_rerun/local/transformer_branch__reinforce__obs__lr0.0003__s0.result.json` | 1 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; superseded by the sibling `.result.v2.json` (experiments/reeval_v2_summary.json) |
| `output/experiments/2026-09-26_rerun/local/transformer_branch__reinforce__obs__lr0.001__s0.result.json` | 1 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; superseded by the sibling `.result.v2.json` (experiments/reeval_v2_summary.json) |
| `output/experiments/2026-09-26_rerun/local/transformer_branch__reinforce__obs__lr0.003__s0.result.json` | 1 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; superseded by the sibling `.result.v2.json` (experiments/reeval_v2_summary.json) |
| `output/experiments/2026-09-26_rerun/local/variant_5_2__reinforce__obs__lr0.0003__s0.result.json` | 1 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; superseded by the sibling `.result.v2.json` (experiments/reeval_v2_summary.json) |
| `output/experiments/2026-09-26_rerun/local/variant_5_2__reinforce__obs__lr0.001__s0.result.json` | 1 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; superseded by the sibling `.result.v2.json` (experiments/reeval_v2_summary.json) |
| `output/experiments/2026-09-26_rerun/local/variant_5_2__reinforce__obs__lr0.003__s0.result.json` | 1 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; superseded by the sibling `.result.v2.json` (experiments/reeval_v2_summary.json) |
| `output/experiments/2026-09-26_rerun/local/variant_5_3__reinforce__obs__lr0.0003__s0.result.json` | 1 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; superseded by the sibling `.result.v2.json` (experiments/reeval_v2_summary.json) |
| `output/experiments/2026-09-26_rerun/local/variant_5_3__reinforce__obs__lr0.001__s0.result.json` | 1 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; superseded by the sibling `.result.v2.json` (experiments/reeval_v2_summary.json) |
| `output/experiments/2026-09-26_rerun/local/variant_5_3__reinforce__obs__lr0.003__s0.result.json` | 1 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; superseded by the sibling `.result.v2.json` (experiments/reeval_v2_summary.json) |
| `output/experiments/2026-09-27_noop_anticipation_heuristic/full/` (whole directory) | 1 | A | STATE TASK-20260928-015 (item 3 auto-reset leak; never regenerated); roadmap P6; output/README.md audit notes; superseded by `full_v2/` |
| `output/benchmarks/` (whole directory) | 8 | A | pre-2026-09-25 runs, before the fix (roadmap P6); carried the fabricated `exposure_bias_resilience` field (STATE TASK-20260928-015 item 2; output/README.md) |
| `output/kaggle_phase2/` (whole directory) | 9 | A | STATE TASK-20260928-015 item 4: phase2_runner.py eval loop accumulated achievements across auto-reset lives; roadmap P6 |
| `output/latency_chunking/craftax_calibration/` (whole directory) | 32 | A | old eval protocol (greedy, survivorship bias; STATE TASK-20260928-015 items 8/9; output/README.md), superseded by `kaggle_v2/` |
| `output/latency_chunking/craftax_calibration_transformer/` (whole directory) | 24 | A | old eval protocol (greedy, survivorship bias; STATE TASK-20260928-015 items 8/9; output/README.md), superseded by `kaggle_v2/` |
| `output/latency_chunking/kaggle/craftax_calibration/` (whole directory) | 2 | A | old eval protocol (greedy, survivorship bias; STATE TASK-20260928-015 items 8/9; output/README.md), superseded by `kaggle_v2/` |
| `output/phase1/tune_1000k_derived/cnn_gru__n64_t64_lr0.0003.json` | 1 | B | code_absent: 2026-10-04_phase1_score_audit/audit_report.json and README "Provenance gaps"; STATE TASK-20261004-022 |
| `output/phase1/tune_1000k_derived/cnn_gru__n64_t64_lr0.001.json` | 1 | B | code_absent: 2026-10-04_phase1_score_audit/audit_report.json and README "Provenance gaps"; STATE TASK-20261004-022 |
| `output/phase1/tune_1000k_derived/cnn_gru__n64_t64_lr0.003.json` | 1 | B | code_absent: 2026-10-04_phase1_score_audit/audit_report.json and README "Provenance gaps"; STATE TASK-20261004-022 |
| `output/phase1/tune_1000k_derived/tf_gru__n64_t64_lr0.0003.json` | 1 | B | code_absent: 2026-10-04_phase1_score_audit/audit_report.json and README "Provenance gaps"; STATE TASK-20261004-022 |
| `output/phase1/tune_1000k_derived/tf_gru__n64_t64_lr0.001.json` | 1 | B | code_absent: 2026-10-04_phase1_score_audit/audit_report.json and README "Provenance gaps"; STATE TASK-20261004-022 |
| `output/phase1/tune_1000k_derived/tf_gru__n64_t64_lr0.003.json` | 1 | B | code_absent: 2026-10-04_phase1_score_audit/audit_report.json and README "Provenance gaps"; STATE TASK-20261004-022 |
| `output/phase1/tune_1000k_derived3/tf_gru_wm__n64_t64_lr0.001.json` | 1 | B | code_absent: 2026-10-04_phase1_score_audit/audit_report.json and README "Provenance gaps"; STATE TASK-20261004-022 |
| `output/phase1/tune_1000k_derived3/tf_gru_wm_random__n64_t64_lr0.001.json` | 1 | B | code_absent: 2026-10-04_phase1_score_audit/audit_report.json and README "Provenance gaps"; STATE TASK-20261004-022 |
| `output/phase1/tune_100k/tf_sc__n16_t32_lr0.0003.json` | 1 | B | code_absent: 2026-10-04_phase1_score_audit/audit_report.json and README "Provenance gaps"; STATE TASK-20261004-022 |
| `output/phase1/tune_100k/tf_sc__n16_t32_lr0.001.json` | 1 | B | code_absent: 2026-10-04_phase1_score_audit/audit_report.json and README "Provenance gaps"; STATE TASK-20261004-022 |
| `output/phase1/tune_100k/tf_sc__n16_t32_lr0.003.json` | 1 | B | code_absent: 2026-10-04_phase1_score_audit/audit_report.json and README "Provenance gaps"; STATE TASK-20261004-022 |
| `output/phase1/tune_100k/tf_sc__n64_t64_lr0.0003.json` | 1 | B | code_absent: 2026-10-04_phase1_score_audit/audit_report.json and README "Provenance gaps"; STATE TASK-20261004-022 |
| `output/phase1/tune_100k_explore/tf_aux0.1__n64_t64_lr0.0003.json` | 1 | B | code_absent: 2026-10-04_phase1_score_audit/audit_report.json and README "Provenance gaps"; STATE TASK-20261004-022 |
| `output/phase1/tune_100k_explore/tf_aux0.1__n64_t64_lr0.001.json` | 1 | B | code_absent: 2026-10-04_phase1_score_audit/audit_report.json and README "Provenance gaps"; STATE TASK-20261004-022 |
| `output/phase1/tune_100k_explore/tf_aux1__n64_t64_lr0.0003.json` | 1 | B | code_absent: 2026-10-04_phase1_score_audit/audit_report.json and README "Provenance gaps"; STATE TASK-20261004-022 |
| `output/phase1/tune_100k_explore/tf_aux1__n64_t64_lr0.001.json` | 1 | B | code_absent: 2026-10-04_phase1_score_audit/audit_report.json and README "Provenance gaps"; STATE TASK-20261004-022 |
| `output/phase1/push_t025/K/TP03__s3000.json` | 1 | B | code_absent (`tp_coef` missing at the recorded commit): 2026-10-08_phase1_push/audit_report.json |
| `output/phase1/push_t025/K/TP03__s3001.json` | 1 | B | code_absent (`tp_coef` missing at the recorded commit): 2026-10-08_phase1_push/audit_report.json |
| `output/phase1/push_t025/K/TP03__s3002.json` | 1 | B | code_absent (`tp_coef` missing at the recorded commit): 2026-10-08_phase1_push/audit_report.json |
| `output/phase1/push_t025/K/TP03__s3003.json` | 1 | B | code_absent (`tp_coef` missing at the recorded commit): 2026-10-08_phase1_push/audit_report.json |
| `output/phase1/push_t025/K/TP1__s3000.json` | 1 | B | code_absent (`tp_coef` missing at the recorded commit): 2026-10-08_phase1_push/audit_report.json |
| `output/phase1/push_t025/K/TP1__s3001.json` | 1 | B | code_absent (`tp_coef` missing at the recorded commit): 2026-10-08_phase1_push/audit_report.json |
| `output/phase1/push_t025/K/TP1__s3002.json` | 1 | B | code_absent (`tp_coef` missing at the recorded commit): 2026-10-08_phase1_push/audit_report.json |
| `output/phase1/push_t025/K/TP1__s3003.json` | 1 | B | code_absent (`tp_coef` missing at the recorded commit): 2026-10-08_phase1_push/audit_report.json |
| `output/phase1/final_1000k_all/cnn_gru__n64_t64_lr0.001.json` | 1 | C | TASK-017 final ruled unreliable: STATE TASK-20261004-022; 2026-10-04 audit README "Status of the claims"; membership: 2026-09-30_phase1_model_families/README.md §1, §4 |
| `output/phase1/final_1000k_derived/cnn_gru__n64_t64_lr0.001.json` | 1 | C | TASK-017 final ruled unreliable: STATE TASK-20261004-022; 2026-10-04 audit README "Status of the claims"; membership: 2026-09-30_phase1_model_families/README.md §1, §4 |
| `output/phase1/final_100k_all/cnn_gru__n64_t64_lr0.001.json` | 1 | C | TASK-017 final ruled unreliable: STATE TASK-20261004-022; 2026-10-04 audit README "Status of the claims"; membership: 2026-09-30_phase1_model_families/README.md §1, §4 |
| `output/phase1/final_100k_derived/cnn_gru__n64_t64_lr0.001.json` | 1 | C | TASK-017 final ruled unreliable: STATE TASK-20261004-022; 2026-10-04 audit README "Status of the claims"; membership: 2026-09-30_phase1_model_families/README.md §1, §4 |
| `output/phase1/final_1000k_derived/logs/cnn_gru__n64_t64_lr0.001.log` | 1 | C | TASK-017 final ruled unreliable: STATE TASK-20261004-022; 2026-10-04 audit README "Status of the claims"; membership: 2026-09-30_phase1_model_families/README.md §1, §4; run log of the deleted final |
| `output/phase1/final_1000k_all/tf_gru__n64_t64_lr0.001.json` | 1 | C | TASK-017 final ruled unreliable: STATE TASK-20261004-022; 2026-10-04 audit README "Status of the claims"; membership: 2026-09-30_phase1_model_families/README.md §1, §4 |
| `output/phase1/final_1000k_derived/tf_gru__n64_t64_lr0.001.json` | 1 | C | TASK-017 final ruled unreliable: STATE TASK-20261004-022; 2026-10-04 audit README "Status of the claims"; membership: 2026-09-30_phase1_model_families/README.md §1, §4 |
| `output/phase1/final_100k_all/tf_gru__n64_t64_lr0.001.json` | 1 | C | TASK-017 final ruled unreliable: STATE TASK-20261004-022; 2026-10-04 audit README "Status of the claims"; membership: 2026-09-30_phase1_model_families/README.md §1, §4 |
| `output/phase1/final_100k_derived/tf_gru__n64_t64_lr0.001.json` | 1 | C | TASK-017 final ruled unreliable: STATE TASK-20261004-022; 2026-10-04 audit README "Status of the claims"; membership: 2026-09-30_phase1_model_families/README.md §1, §4 |
| `output/phase1/final_1000k_derived/logs/tf_gru__n64_t64_lr0.001.log` | 1 | C | TASK-017 final ruled unreliable: STATE TASK-20261004-022; 2026-10-04 audit README "Status of the claims"; membership: 2026-09-30_phase1_model_families/README.md §1, §4; run log of the deleted final |
| `output/phase1/final_100k_derived.log` | 1 | C | TASK-017 final ruled unreliable: STATE TASK-20261004-022; 2026-10-04 audit README "Status of the claims"; membership: 2026-09-30_phase1_model_families/README.md §1, §4; driver log of the 100k cnn_gru / tf_gru finals |
| `output/phase1/final_100k_derived_cnn.log` | 1 | C | TASK-017 final ruled unreliable: STATE TASK-20261004-022; 2026-10-04 audit README "Status of the claims"; membership: 2026-09-30_phase1_model_families/README.md §1, §4; driver log of the 100k cnn_gru / tf_gru finals |
| `output/phase1/final_100k_derived_tfgru.log` | 1 | C | TASK-017 final ruled unreliable: STATE TASK-20261004-022; 2026-10-04 audit README "Status of the claims"; membership: 2026-09-30_phase1_model_families/README.md §1, §4; driver log of the 100k cnn_gru / tf_gru finals |

## Not deleted, unclear

Kept because the task's criteria do not clearly name them.

| path | why it was kept / why it is doubtful |
|---|---|
| `output/latency_chunking/kaggle/craftax_calibration_transformer/`, `kaggle/index*.json`, `kaggle/*.log`, `logs/`, `index.json` | Not named. Probably the same old eval protocol as the deleted runs; not pulled, so unverified. `output/README.md` calls the transformer mirror the apples-to-apples comparison of its time; `kaggle_v2/` supersedes it. |
| `output/experiments/2026-09-27_noop_anticipation_heuristic/full.log` | Log of the superseded `full/` run; prints inflated `crafter_score`. |
| `*.train_log.jsonl` and logs in `2026-09-27_passive_wm_v2/` and beside the 23 deleted `.result.json`; `stageB_summary.txt`, `pf_summary.txt` | Only result files were named. Training curves, or summaries that may quote pre-fix scores. |
| `output/experiments/2026-09-27_passive_wm_v2/` `pf_full/pfirst_results.json`, `stageA*/` | World-model fit and probe files, not among the 30 result files. |
| `output/experiments/2026-09-25_candidates_smoke/`, `2026-09-25_physics/`, `2026-09-26_hybrid/`, `2026-09-25_idea6/stageA*/` | Not named by the criteria. |
| Logs of the B runs (`output/phase1/tune_*/logs/`, `push_t025/logs/`), `selection.json` / `table.txt` in those tuning directories | Only the result files were named. The tables may include deleted runs. |
| `output/phase1/sweep_final_1000k_cnn.log`, `sweep_final_1000k_tfgru.log` | Sweep driver logs of the C finals; outside the `final_*` paths named. |
| `output/phase1/final_1000k_all/{ach.md,table_vs_gru.md}`, `final_100k_all/table.md` | Aggregate tables that still contain the `tf_gru` / `cnn_gru` rows next to kept arms. Do not cite those rows. |
| `docs/experiments/2026-09-30_phase1_model_families/`, `docs/Latex/` | Outside `output/`; already carry the erratum. |

## Side effects

* `scripts/generate_benchmark_plots.py` reads `output/benchmarks/kaggle_benchmark_results.json`, now deleted.
* `scripts/audit_phase1_results.py` now sees fewer files than the committed `audit_report.json` files list; those reports are historical and unchanged.
