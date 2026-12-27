# Results: predictor A/B and oracle limits, E1-E5 (TASK-20261223-046)

**Update 2026-12-27 (TASK-20261226-048):** E1 now has 4 seeds for W0, W2, X0 and X1, and no verdict changed: [RESULTS_E1.md](../2026-12-26_phase1_final/RESULTS_E1.md). E3 stays NO-GO; whether the PC and
Kaggle lanes differ is still not resolved ([RESULTS_RERUN.md](../2026-12-26_phase1_final/RESULTS_RERUN.md), [L0.md](../2026-12-26_phase1_final/L0.md)).

**Verdict: E3 is NO-GO.** By the pre-registered rule, learned-model imagination is closed for Phase 1 at this compute.

1. **Which predictor?** W2, the small tokenised block-causal model. It meets every line, and so does X1 (P5: admissible (owner ruling 2026-12-26)). X0, W0 and W1 do not (2 seeds).
2. **Is one imagined step enough if everything hard to predict is discarded?** No. The best gated oracle arm reaches 54.36 `reward_pct`; the line is 56.5 (4 seeds). Without the gate, horizon 1 stays below the line too (55.96).
3. **How accurate must the predictor be?** Not answered. E4 was to run only after a GO. E5 does not show which half of the v2 model loses the gain (2 seeds).

**Next step (exactly one): write the proposal for the model-free off-policy recurrent learner**, design (c) of
[REDESIGN_PROPOSAL.md](../2026-12-22_phase1_recovery/REDESIGN_PROPOSAL.md). A document only: no code and no runs.

No roadmap gate was run or passed (`gate_id` none, `current_phase` 1). E2, E3 and E5 step the simulator during training: they are upper-bound controls, not results of an
architecture. A GO would not have been a gate pass either. Every run used tuning seeds (7400-7401, or 7400-7403) and 999,424 env steps, and every scored GPU run used a Tesla T4.
SE = sample standard deviation / sqrt(n); with 2 seeds it only says how close the two are.

Pre-registration: [README.md](README.md). All tables, recomputed from the files: [TABLES.md](TABLES.md). Audit: [RELIABILITY.md](RELIABILITY.md).
Reports: [E1_TREES](E1_TREES.md), [E1_V3](E1_V3.md), [E1_W2](E1_W2.md), [E2](E2.md), [E3](E3.md), [E4](E4.md), [E5](E5.md).

## The "Reading" table of the README, filled in

| result | outcome | number | conclusion | sample |
|---|---|---|---|---|
| E1: X0 sufficient | **no** | reward MSE ratio 0.379, line 0.30; the other three lines are met | trees on the raw observation do not predict the reward well enough | 2 seeds |
| E1: only X1 sufficient | **does not apply** | X1 meets all lines (ratio 0.170), but so does W2 | no P5 ruling is needed to have a sufficient predictor | 2 seeds |
| E1: only W2 or W1 sufficient | **W2 yes, W1 no**; the word "only" is not met, because X1 passes too | W2 0.9951 / 0.249 / 0.897, recall 0.993; W1 0.879 / 0.431 / 0.765, recall 0.819 | the README's order (X0, neural arms, X1) picks W2; trees are not needed. More training alone (W1) does not explain it. That the input representation was the defect is suggested, not shown: W2 also has 16 steps of context and another reward read-out | 2 seeds |
| E1: none sufficient | **no** | two arms are sufficient | does not apply | 2 seeds |
| E2: 4:1 not above 2:1 | **did not occur** | 4:1 − 2:1 = +1.31 ± 0.87 (1.5 SE), one seed negative | the mean is higher, but the step is not resolved. It passed the 1.0 trigger, so E3 also ran at 4:1 | 4 seeds |
| E3: GO | **no** | 53.60 / 51.36 / 53.13 / 54.36 against 56.5 (4 configurations) | nothing is built; no threshold from E4 | 4 seeds |
| E3: NO-GO | **yes** | best configuration −2.14, or 3.4 SE below the line; `score_pct` 22.99 is above 16.77 | learned-model imagination is closed for Phase 1; proposal for design (c) only | 4 seeds |

## E1: predictors on the last 30 % of training

Seed 7400 / 7401, then the mean. The owner's line is the first three metrics; the validity condition is the added one.

| arm | success accuracy >= 0.95 | reward MSE ratio <= 0.30 | inventory + intrinsics exact >= 0.80 | success recall >= 0.95 (added) | owner's line | added condition | sufficient |
|---|---|---|---|---|---|---|---|
| W0 | 0.710 / 0.724, 0.717 | 0.556 / 0.492, 0.524 | 0.574 / 0.607, 0.590 | 0.545 / 0.586, 0.566 | no | no | **no** |
| W1 | 0.879 / 0.879, 0.879 | 0.438 / 0.425, 0.431 | 0.759 / 0.771, 0.765 | 0.815 / 0.822, 0.819 | no | no | **no** |
| **W2** | 0.995 / 0.995, 0.995 | 0.251 / 0.247, 0.249 | 0.895 / 0.899, 0.897 | 0.993 / 0.993, 0.993 | yes | yes | **yes** |
| X0 | 0.992 / 0.989, 0.991 | 0.381 / 0.376, 0.379 | 0.889 / 0.892, 0.890 | 0.989 / 0.985, 0.987 | no | yes | **no** |
| X1 [P5: admissible (owner ruling 2026-12-26)] | 0.992 / 0.992, 0.992 | 0.165 / 0.175, 0.170 | 0.891 / 0.895, 0.893 | 0.988 / 0.989, 0.988 | yes | yes | **yes** |

* **The added condition changed no verdict.** Every arm that meets the owner's line also meets it.
* No arm reaches the accuracy of 0.998 (information only).
* **The pooled lines hide rare events.** W2 predicts 0.0 / 4.2 % of the successful iron collections, 80.1 / 87.4 % of the stone pickaxes and 79.0 / 53.2 % of the stone swords.
  X1 finds 5.9 / 20.8 % of the iron collections. Iron tools and diamond never succeed in the logs, so nothing is known about them.
* W2 misses the reward line at 200k-300k steps (0.327 / 0.302), where imagination would start (exploratory window).
* `reward_pct` and `score_pct` in the predictor files, and so in MLflow, are those of the logging policy, not of the predictor.

Learning curve, mean of the two seeds, over the 10 rollouts after each point:

| transitions | reward MSE ratio W0 / W1 / W2 / X0 / X1 | success recall W0 / W1 / W2 / X0 / X1 |
|---|---|---|
| 49,152 | 0.957 / 0.848 / 0.463 / 0.673 / 0.514 | 0.086 / 0.148 / 0.895 / 0.942 / 0.958 |
| 98,304 | 0.933 / 0.733 / 0.406 / 0.541 / 0.353 | 0.110 / 0.257 / 0.945 / 0.946 / 0.963 |
| 200,704 | 0.783 / 0.568 / 0.299 / 0.443 / 0.280 | 0.148 / 0.600 / 0.963 / 0.985 / 0.976 |
| 401,408 | 0.614 / 0.524 / 0.308 / 0.395 / 0.207 | 0.334 / 0.669 / 0.967 / 0.984 / 0.990 |
| 700,416 | 0.557 / 0.438 / 0.266 / 0.395 / 0.173 | 0.503 / 0.801 / 0.995 / 0.997 / 0.996 |

## Policy runs per seed (`reward_pct` / `score_pct`)

| arm | 7400 | 7401 | 7402 | 7403 | mean `reward_pct` ± SE | mean `score_pct` ± SE | n |
|---|---|---|---|---|---|---|---|
| E1 log run | 48.70 / 20.36 | 48.69 / 19.01 | - | - | 48.69 ± 0.01 | 19.68 ± 0.68 | 2 |
| C0, no imagination | 48.70 / 20.36 | 48.21 / 18.29 | 50.71 / 21.64 | 51.03 / 21.42 | 49.66 ± 0.71 | 20.43 ± 0.77 | 4 |
| E2 1:1 | 51.88 / 20.25 | 49.91 / 17.52 | 52.41 / 17.43 | 52.81 / 21.28 | 51.75 ± 0.64 | 19.12 ± 0.97 | 4 |
| E2 2:1 | 53.60 / 22.65 | 54.49 / 21.81 | 56.02 / 23.11 | 54.51 / 23.70 | 54.66 ± 0.50 | 22.82 ± 0.40 | 4 |
| E2 4:1 | 56.48 / 23.66 | 57.08 / 24.98 | 55.20 / 23.36 | 55.08 / 21.91 | 55.96 ± 0.49 | 23.48 ± 0.63 | 4 |
| E3-adj 2:1 | 54.42 / 23.42 | 53.09 / 23.16 | 53.60 / 22.38 | 53.27 / 22.80 | 53.60 ± 0.30 | 22.94 ± 0.23 | 4 |
| E3-view 2:1 | 54.95 / 22.74 | 49.41 / 19.48 | 49.18 / 18.89 | 51.88 / 17.65 | 51.36 ± 1.35 | 19.69 ± 1.09 | 4 |
| E3-adj 4:1 | 52.91 / 22.28 | 52.56 / 21.88 | 55.70 / 23.51 | 51.35 / 17.86 | 53.13 ± 0.92 | 21.38 ± 1.22 | 4 |
| E3-view 4:1 | 52.97 / 22.22 | 53.60 / 22.84 | 55.52 / 24.37 | 55.34 / 22.56 | 54.36 ± 0.63 | 22.99 ± 0.47 | 4 |
| E5 obssimvec 1:1 | 50.87 / 21.45 | 49.91 / 17.67 | - | - | 50.39 ± 0.48 | 19.56 ± 1.89 | 2 |
| E5 obssimmap 1:1 | 50.30 / 19.73 | 50.83 / 19.43 | - | - | 50.57 ± 0.27 | 19.58 ± 0.15 | 2 |

`adj` discards steps with a hostile mob adjacent, `view` with one in view; both also discard moves that show unseen terrain. The log run repeats C0 with the same recipe.

## Paired differences to C0 of the same seed (`reward_pct` / `score_pct`)

| arm − C0 | 7400 | 7401 | 7402 | 7403 | mean `reward_pct` ± SE | mean `score_pct` ± SE | n |
|---|---|---|---|---|---|---|---|
| E1 log run | +0.00 / +0.00 | +0.48 / +0.72 | - | - | +0.24 ± 0.24 | +0.36 ± 0.36 | 2 |
| E2 1:1 | +3.18 / -0.11 | +1.70 / -0.76 | +1.70 / -4.21 | +1.78 / -0.14 | +2.09 ± 0.36 | -1.31 ± 0.98 | 4 |
| E2 2:1 | +4.90 / +2.29 | +6.29 / +3.53 | +5.31 / +1.47 | +3.48 / +2.28 | +4.99 ± 0.58 | +2.39 ± 0.42 | 4 |
| E2 4:1 | +7.78 / +3.30 | +8.88 / +6.69 | +4.49 / +1.72 | +4.05 / +0.49 | +6.30 ± 1.20 | +3.05 ± 1.34 | 4 |
| E3-adj 2:1 | +5.72 / +3.06 | +4.88 / +4.87 | +2.89 / +0.74 | +2.24 / +1.37 | +3.93 ± 0.82 | +2.51 ± 0.93 | 4 |
| E3-view 2:1 | +6.25 / +2.38 | +1.21 / +1.19 | -1.53 / -2.75 | +0.85 / -3.77 | +1.70 ± 1.63 | -0.74 ± 1.49 | 4 |
| E3-adj 4:1 | +4.21 / +1.92 | +4.35 / +3.60 | +4.99 / +1.87 | +0.32 / -3.56 | +3.47 ± 1.06 | +0.96 ± 1.56 | 4 |
| E3-view 4:1 | +4.26 / +1.86 | +5.40 / +4.55 | +4.81 / +2.73 | +4.31 / +1.13 | +4.70 ± 0.26 | +2.57 ± 0.74 | 4 |
| E5 obssimvec 1:1 | +2.17 / +1.09 | +1.70 / -0.62 | - | - | +1.94 ± 0.23 | +0.24 ± 0.85 | 2 |
| E5 obssimmap 1:1 | +1.60 / -0.63 | +2.63 / +1.14 | - | - | +2.11 ± 0.51 | +0.26 ± 0.89 | 2 |

* Against the ungated arm of the same ratio, the gate costs 1.06 ± 0.68 (`adj`) and 3.30 ± 1.77 (`view`) at 2:1, and 2.83 ± 1.13 and 1.60 ± 1.09 at 4:1. That is 1.5 to 2.5 SE: suggested, not
  settled, and the cause is not shown (4 seeds).
* 1:1 raises `reward_pct` but not `score_pct` (4 seeds).
* E5: `obssimvec` − `obssimmap` = −0.18 ± 0.75 (2 seeds).

## Learning curves of the policy runs

Training return in ten equal parts of the 999,424 steps, mean over the seeds. Imagination starts at 10 %.

| arm | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 log run | 2.88 | 4.10 | 4.76 | 5.81 | 7.09 | 7.52 | 8.25 | 8.74 | 9.35 | 9.77 |
| C0, no imagination | 2.84 | 4.12 | 4.75 | 5.83 | 6.77 | 7.45 | 8.04 | 8.84 | 9.52 | 10.00 |
| E2 1:1 | 2.87 | 3.92 | 5.01 | 6.65 | 7.75 | 8.53 | 9.05 | 9.36 | 9.70 | 10.19 |
| E2 2:1 | 2.81 | 4.04 | 5.57 | 7.45 | 8.41 | 9.22 | 9.65 | 10.04 | 10.33 | 11.02 |
| E2 4:1 | 2.77 | 4.08 | 5.91 | 7.81 | 8.84 | 9.42 | 10.01 | 10.38 | 10.94 | 11.36 |
| E3-adj 2:1 | 2.82 | 4.20 | 5.54 | 7.01 | 7.79 | 8.47 | 8.93 | 9.57 | 10.11 | 10.67 |
| E3-view 2:1 | 2.81 | 4.12 | 5.49 | 6.78 | 7.76 | 8.24 | 8.81 | 9.25 | 9.60 | 10.30 |
| E3-adj 4:1 | 2.81 | 4.30 | 5.83 | 7.45 | 8.34 | 8.81 | 9.55 | 10.04 | 10.18 | 10.68 |
| E3-view 4:1 | 2.84 | 4.11 | 5.74 | 7.16 | 8.13 | 8.65 | 9.25 | 9.60 | 10.23 | 10.74 |
| E5 obssimvec 1:1 | 2.85 | 3.84 | 4.90 | 5.99 | 7.07 | 8.13 | 8.47 | 8.96 | 9.55 | 10.14 |
| E5 obssimmap 1:1 | 2.82 | 4.02 | 4.90 | 5.99 | 7.55 | 8.36 | 8.84 | 9.11 | 9.67 | 10.06 |

## Discard shares of E3 (% of imagined transitions, mean of 4 seeds)

| configuration | (a) unseen terrain | (b) hostile mob | both | discarded | kept imagined : real |
|---|---|---|---|---|---|
| E3-adj 2:1 | 29.8 | 15.0 | 4.7 | 40.0 | 1.20 |
| E3-view 2:1 | 29.7 | 37.5 | 11.9 | 55.3 | 0.89 |
| E3-adj 4:1 | 30.6 | 14.5 | 4.6 | 40.5 | 2.38 |
| E3-view 4:1 | 30.5 | 37.9 | 12.3 | 56.2 | 1.75 |

(a) and (b) each include "both". The discarded share grows during training: the kept share of E3-adj 2:1 falls from 79 % to 55 %.

## Cost

| part | lane | runs | time per run | GPU-hours | plan |
|---|---|---|---|---|---|
| E1 log runs, W0, W1, W2 | Kaggle T4 | 8 + 2 code checks | log 8 min, W0 2.5 min, W1 26 min, W2 3.2-3.3 h | 7.73 | 8.3 |
| E2 | Kaggle T4 | 16 | C0 421 s, 1:1 544 s, 2:1 543 s, 4:1 600 s | 2.36 | 2.3 |
| E3 | Kaggle T4 | 16 | 543-597 s | 2.55 | 2.6-3.5 |
| E4 | - | 0 | not run | 0 | 2.0 |
| E5 | Kaggle T4 | 4 | 665-670 s | 0.75 | 1.0 |
| **total** | | | | **13.4** | about 17, at most 18 |
| E1 X0, X1 | PC CPU, 3 threads | 4 | fitting 1.5-1.8 h | none (6.7 h of fitting) | "hours" |

GPU-hours are the summed job times on one GPU. Two jobs share a kernel, so the ten kernels took 7.2 session hours; the smoke kernel (0.11 h) is extra. **No reduction was applied**, because the
projection stayed below 30 GPU-hours. E4 is missing because of the NO-GO, not to save time. Wall times of different hardware are not compared.

## Grounds for reliability

From the independent audit ([RELIABILITY.md](RELIABILITY.md)). It found no violation that invalidates an arm; all 48 files pass the schema and rule checks, and 2,800 numbers in the reports match the files.

**Tested** (the registered comparison was run and is clear of its line)

* W2 and X1 meet the lines, X0, W0 and W1 do not, for the registered range and one untuned setting per arm (2 seeds).
* More imagined data at horizon 1 helps: 1:1, 2:1 and 4:1 are 5.8, 8.6 and 5.3 SE above C0 in `reward_pct`; 2:1 is 4.1 SE above 1:1 (4 seeds, simulator as model).
* E3 is NO-GO at horizon 1: all four configurations are at least 3.4 SE below the line (4 seeds).

**Only suggested**

* 4:1 is better than 2:1 (4 seeds). The gate costs reward (4 seeds). W2's token input is what fixes the old model (2 seeds).

**Not shown**

* That a learned model works, or fails, inside imagination. No learned predictor was used there, apart from the old v2 model in E5.
* **Anything about longer horizons.** The registered consequence closes learned-model imagination as a whole, but the evidence covers horizon 1. The horizon-16 oracle of TASK-041 reached 60.53 at 2:1
  (PC, other seeds). Closing the route is a decision fixed in advance, not a proof.
* The tolerated error rate (E4), and which half of the v2 model fails (E5).
* That the lane does not matter. The 1:1 arm gave 51.75 ± 0.64 here (4 seeds) and 55.53 ± 0.61 in TASK-041 (PC, 2 seeds), 3.8 lower. Seeds, GPU and code differ, and no seed was run on both
  lanes. If this were an offset of the lane, three of the four E3 means would pass 56.5. C0 shows no such offset (49.66 here, 48.76-50.51 before). This is the main open doubt about the NO-GO.

GPU runs do not repeat exactly: the same recipe and seed 7401 gave 48.21 and 48.69.

## Deviations and failures

* **Lane of E1:** planned for the PC GPU, moved to Kaggle T4 by an amendment before any E1 result, because the PC was closed to GPU jobs. The planned comparison of the two lanes was lost.
* **W2's optimiser settings have no amendment.** They were fixed in committed code before any kernel scored an arm.
* A stopped PC check printed the score of the untrained W0 on one rollout before the tree amendment was written.
* X1's memory uses fixed latches instead of the learned memory of model v3, as registered.
* The tree arms ran with 3 threads each instead of 4.
* **No scored run failed or was repeated** (48 of 48). Two code checks did not finish and are recorded in MLflow as unfinished runs: the stopped W0 check, and the first W2 smoke run
  (missing checkpoint directory, fixed before the scored runs).
* E4 was not run, as registered.

## Open owner decisions

1. **G1.1:** does GRU-TP's pass on the second pre-registered block count?
2. **P5, `rs0`:** is the rs0 reward coefficient admissible?
3. **P5, E1 and E3 features:** are the relational features (X1), the map memory (E3 gate) and the latch memory (X1) admissible in a candidate? Not urgent after the NO-GO.
   *Note 2026-12-26 (owner ruling):* the relational features of X1 (cell in front of the agent, per-class counts of cells in view, latch-style
   episode memory) are admissible (P5: admissible (owner ruling 2026-12-26)), and X1 is the selected predictor for the later open-loop phases. The E1 reading above (W2 by the
   registered order) is unchanged. Only the map memory (E3 gate) stays open; `rs0` (item 2) has no ruling. The E3 NO-GO stands.
4. **Kaggle record:** the repository's `kaggle.json` was replaced on 2026-12-23 and the lane works. The broker record `kaggle/main` was not touched and is still refused until the owner replaces it.

## Records

Result files: `results/` here, and the same 48 files in `output/phase1/predab_t046/` (Git LFS). MLflow: 48 runs, all registered. Seeds 192-201 and 574-583 were not used.
