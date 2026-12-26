# Reliability of the TASK-047 results (independent audit)

**Verdict: no rule of the pre-registration and none of P1-P12 was violated in a way that touches the result, and no result number is wrong. Stage 1 is a NO-GO.**
Best configuration Q2: 36.434662 `reward_pct` (line 54.0) and 7.944840 `score_pct` (line 16.77), recomputed from the result files.

Four statements in the reports were corrected (last section); none changes a result. Three small deviations and open items are listed under "Deviations".

Written 2026-12-26 from the committed files. Only stage 1 and the smoke were reached; stage 2 and the final block were not run, and L0 was deferred. The numbers were recomputed with separate code
that does not import `scripts/aggregate_rq.py`. Nothing was trained, and no result file, line or verdict rule was changed.

## What each claim rests on

*Tested* = the registered comparison was run and is clear of its line. *Suggested* = the data point that way but do not settle it. *Not shown* = the data cannot carry it.
SE = sample SD / sqrt(n); with n = 2 it only says how close the two seeds are.

| claim | evidence | n | strength |
|---|---|---|---|
| **No configuration reaches the stage-1 lines** | best mean 36.43 ± 0.92 / 7.94 ± 0.14; best single run of all 16: 37.36 `reward_pct`, 8.68 `score_pct` | 8 configurations x 2 | **tested**, for these settings. The gap is 17.6 `reward_pct`; seeds of one configuration differ by at most 1.85. Taking the best of 8 favours GO |
| **RQ is below the control C0 on the same seeds** | Q2 - C0 = -13.03 ± 0.53 / -12.64 ± 0.30; all 16 paired differences are negative on both metrics | 2 per configuration | **tested** for the size seen here; the **cause is not shown** (learner, compute, batch size, target rule and tuning history all differ) |
| Q2 is the best of the eight | Q2 - Q7 = +2.40 ± 1.53, Q2 - Q1 = +3.51 ± 0.93 | 2 | **suggested**; irrelevant to the verdict, since all eight fail |
| Resets help | +11.08, +9.48, +11.23 `reward_pct` in three pairs | 2 per pair | **suggested** (all six seed differences positive); not tested as a hypothesis |
| The auxiliary helps | +5.95, +2.40, +4.15 | 2 per pair | **suggested**; at U = 32 with resets one seed gives only +0.87 |
| U = 128 is worse than U = 32 | -3.51, -7.06, -5.11 | 2 per pair | **suggested** for `reward_pct`. For `score_pct` one of six seed differences is positive |
| U = 32 equals U = 8 without resets | +0.03 ± 0.77 | 2 | **not shown**: no equivalence test, and U = 8 with resets was not run |
| Runs recover after the last reset | training return rises in Q1, Q2, Q4, Q7 | 2 each | **suggested**; learning-rate decay and more data act at the same time |
| Why RQ stops at the wood stage | stone is collected in 0.0-7.4 % of the episodes, by C0 in 80.7 % | - | the observation is **tested**; the reason is **not shown** |
| G1.2, stage 2, final block, lane check | not run | 0 | **not shown** |

## What a NO-GO does not prove

* **Not "replay cannot reach G1.2".** One learning rate, one temperature schedule, one n, one target rate and one batch size were used. Only the ratio (8, 32, 128), the resets and the auxiliary varied, and there were 2 seeds.
* **Not "PPO beats off-policy learning".** The control had far more tuning in earlier tasks (README section 10, "Tuning budgets"); RQ had none. This asymmetry works against RQ.
* **Not which part fails.** Candidates named before the runs are uncorrected 5-step targets, exploration by softmax noise only and early random data kept in the buffer. No run separates them.
* **Nothing about the proposed architecture.** RQ contains none of its parts.
* **Nothing about longer training.** The training return of Q2 and Q7 was still rising at the end.

## What a PASS would not have proved

There was none. For later attempts of this kind:

* The reference `MFRL_best` (Dedieu et al. 2025, arXiv 2502.01591v3, Table 1: 55.49 ± 1.33 / 16.77 ± 1.11) uses images, ours the symbolic observation. A pass is not "better on images".
* RQ trains on each real transition up to 128 times, the control 4 times. A gain would be extra compute per step, not "accuracy without scaling".
* No part of the architecture would have been tested.

## Rule checks

| check | result | evidence |
|---|---|---|
| README before the first result | yes | `62d2d8e`, 07:49 JST; first results committed 09:01. The commits recorded in the smoke and stage-1 files already contain it |
| aggregation script before the first result | yes | `37fb2a3`, 07:51; unchanged since |
| amendments dated and in time | yes | one amendment, A1 (`848a8b2`, 08:42). The smoke files record that commit. The diff adds A1 and changes nothing above it |
| verdict rule applied as registered | yes | highest unrounded mean `reward_pct` over 7500-7501 is Q2; both lines are missed |
| configurations dropped only from the end | none dropped | all 8 x 2 + 2 runs exist |
| seeds | yes | stage 1: 7500-7501; smoke: 7590-7592. No other committed plain-text result uses them |
| final seeds unused | yes | no result file or job of this task uses 192-201 or 574-583. The stage-2 seeds 7510-7513 stand only in the unused template `jobs/t047-s2-template.json`; earlier reports also call the final seeds unused |
| one lane | yes | Tesla T4 in all 23 files, same package versions in every kernel, craftax 1.7.0 |
| one `code_sha256` per stage | yes | RQ `030aa96b`, C0 `a297a0c5`. Recomputed from the recorded commits `848a8b2`, `4904a976`, `5872ea91`: identical. The two hashes differ because each includes its own runner |
| clean tree, labels | yes | `git_dirty` false, `EP-A-tuning` / `tune` or `diag-rq-smoke` / `diag`, `gate_id` null, `gate_eligible` false |
| env steps | yes | 999,424 in every stage-1 file, counted by the RQ driver too; 98,304 in the smoke |
| evaluation | yes | 256 episodes, **0 censored** in all 23 files; first episode of fresh envs, final parameters |
| sampled at the final temperature | yes | code read: `RQArm.step` returns Q / 0.01 and the shared evaluator draws with `jax.random.categorical`. The hash shows that this code ran |
| update-to-data ratio, measured | yes | 7.869 / 31.475 / 125.902 = U x 240/244; 3,840 / 15,360 / 61,440 optimiser steps; 7,864,320 / 31,457,280 / 125,829,120 trained transitions |
| only registered factors vary | yes | the stored `config` of all RQ runs is equal except `utd`, `reset_at`, `tp_coef`, and equals README section 3 |
| control | yes | `config` and `arm_kwargs` equal `C0__s7400.json` of TASK-046; 49.47 ± 0.39 here, 49.66 ± 0.71 there |
| parameters (P11) | yes | 1,121,237 with and 879,763 without the auxiliary, 879,763 deployed. The target copy (879,763) is reported apart and not in the total |
| reward unchanged (P5) | yes | code read: the environment reward is stored and used as it is; C0 has `rew_small` 1.0 |
| no simulator access (P3, P4) | yes | code read: the env state is only stepped with the sampled action. The buffer holds observation, action, reward, done and GRU states. Achievements are read by the evaluator only |
| real metrics (P1, P2) | yes | `reward_pct` and `score_pct` recomputed from the 22 stored rates agree in all 23 files; every run log shows the same values as its file |
| old or quarantined results (P6), protocols (P7) | yes | none used; smoke values are not compared with papers |
| evaluation seeds (P8), seeds listed | yes | selection on tuning seeds only; every seed is in STAGE1.md |
| equal effort (P9) | disclosed | same env steps and evaluator; more compute for RQ, more earlier tuning for C0 |
| counted steps (P10) | yes | the 20,480 random steps are included. The probe's 999,424 random steps trained no reported policy and are disclosed |
| paper numbers with source (P12) | fixed | STAGE1.md used 16.77 without its source and caveat |
| failures recorded | none occurred | 18 stage-1 and 6 smoke jobs, each once, all `rc=0`; no error in the logs |
| smoke rule | yes | Q1 beats random on both metrics on three seeds; 5 of 9 runs, 1 of 3 rounds |

`aggregate_rq.py --stage S1 --check`: matches, verdict given. `validate()` finds nothing missing in 23 files. `audit_phase1_results.py` reports `code_absent` for the 21 RQ files. This is a false alarm: it looks for the arm
in `ARM_BUILDERS`, but RQ has its own runner, and the recomputed hashes match.

## Deviations and open items

* **The control's runner was not "unchanged"** as README section 4 says. `b7b45ba` added the option `--gate-id` to `run_epa_mini.py` before any run, without an amendment. The diff only checks and records that option; it cannot affect training or evaluation.
* **No quota amendment was needed**, but the order "project before looking at the scores" cannot be proved: projection and first scores are in one commit. Nothing was dropped, so it had no effect.
* **MLflow and the LFS copies are missing**, as STAGE1.md says. The project rules ask for the ingest after every run. (Update 2026-12-26, after the audit: both were done at close-out. Six files had already been ingested under wrong source keys, which this audit did not see; see RESULTS.md.)

## Numbers in the reports

| report | compared with the files | wrong |
|---|---|---|
| TABLES_S1.md | all cells of the run table and the achievement table (486), means, paired differences | 0 |
| STAGE1.md | 54 cells per seed, 19 rows of differences and contrasts, training returns, times, session hours | 0; one false comparison |
| SMOKE.md | results, counts, Q-scale table, timings, projections | 2 inputs, without effect |
| S1_PROJECTION.md | times and projection; the quota read-outs have no stored file | 0 |
| STAGE2.md, FINAL.md | all | 0 |
| L0.md | setting and 19 read-outs against `results/L0/pc_setting.log` | 0 |

Corrections made with this audit:

| report | was | now |
|---|---|---|
| STAGE1.md | the 17.6 gap is "large against" a seed noise of 10-20 | false, 17.6 lies inside that range. The argument is the spread measured here, at most 1.85 |
| STAGE1.md | 16.77 without source | source and observation caveat added |
| SMOKE.md | evaluation "measured 165 s" | 163 s, the largest value in the files; projections unchanged |
| SMOKE.md | C0 took 430-437 s in TASK-046 | 400-437 s; the old range covered two of the four seeds |

## Limits of this audit

* Result files hold no time stamps. The order rests on git times and, more strongly, on the commit and code hash stored in each file.
* Most files under `output/` are LFS pointers here, so the seed search covers plain files, file names and reports only.
* Trained parameters were not kept, so no evaluation could be repeated. The review's tests were not run again.

## Wording RESULTS.md may use

* "Stage 1 is a NO-GO: the best of eight configurations (U = 32, resets, auxiliary) has 36.43 ± 0.92 `reward_pct` and 7.94 ± 0.14 `score_pct` over 2 seeds, against lines of 54.0 and 16.77. Stage 2 and the final block were not run, and no gate is claimed."
* "On the same seeds it is 13.0 ± 0.5 `reward_pct` below the PPO control GRU-TP (49.47 ± 0.39)."
* "At n = 2 the runs suggest that resets and the auxiliary help this learner and that U = 128 is worse than U = 32."
* "This covers one untuned recurrent Q-learner with U up to 128. It says nothing about the proposed architecture."
* "The lane check L0 was not run; the doubt from TASK-046 stays open."

Not: "replay cannot reach G1.2", "PPO is better than off-policy learning", "resets help" without "suggest", or "more replay does not help" as a general statement.
