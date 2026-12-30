# PROPOSAL, not decided: lines for G5.1 and G5.2

2026-12-28. For the owner, who sets the lines in `MASTER_GUIDANCE.xml`. Until then they stay `to_set` and no gate run is allowed. Nothing was run for this file.

**Update 2026-12-29:** the two pre-checks were run. The recommendation is now to set neither line for a gate run yet, see [Pre-check results](#pre-check-results-2026-12-29). The table below is the state before them.

**Update 2026-12-30:** the screening of a learned check for G5.2 is done (50 runs on tuning seeds). The check won nothing back, and both commit lengths are far outside the margin. **The recommendation for G5.2 is now to drop it in its present form.** For G5.1 nothing changes. See [G5.2 screening](#g52-screening-2026-12-30). Not decided.

| gate | recommended line | runs | Kaggle cost |
|---|---|---|---|
| G5.1 | **A1:** better than the control **and** better than the same agent with a predictor trained on shuffled labels; 20 seeds | 60 | about 130 to 137 GPU-hours (assumption, not measured) |
| G5.2 | **B3:** commit 4 actions; at most 2 points worse than the control; at least 50 % of steps under a commit; decision cost at most 75 %; the check beats a random check; 20 seeds | 60 | about 7 to 12 GPU-hours (assumption, not measured) |

**Two things do not work as the roadmap words them:**
* **G5.1, "equally well at lower cost":** adding a part to the same agent raises parameters and training time by construction. Only "acts better" can be tested under the present rules.
* **G5.2, "better" or "faster":** a commit removes information, so no gain in score should be expected. Committing also does not speed up our batched training. What can be tested is "about as good with less decision work".

## Common to both gates

**Control agent:** GRU-TP (`gru256+ln+skip+tp1`, arm Z2), the arm that passed G1.1. The larger Z3 is not shown to be better, and Z4 varies too much between seeds [R]. Z2 scored 49.26 ± 0.40 `reward_pct` and 18.57 ± 0.57 `score_pct` [R]. It already has a training-only head that predicts the next observation and reward. So a gain must come on top of that head.

**Rule:** d = arm with the part minus control, per seed. "Better" means mean(d) - 2 SE > 0. "Not worse by margin M" means mean(d) - 2 SE > -M. SE = SD(d) / sqrt(n).

**Smallest detectable effect** = (2 + 0.84) x SD / sqrt(n), for 80 % power. This is a normal approximation. For a margin M, the rule passes with 80 % power if the true difference is at least -M + that value.

| assumed SD of d | where it comes from | n = 10 | n = 20 | n = 30 |
|---|---|---|---|---|
| 1.72 `reward_pct` | Z2 - Z1, block Z [Z] | 1.54 | **1.09** | 0.89 |
| 2.60 `reward_pct` | same two arms, block H, the largest of five blocks [H] | 2.34 | 1.65 | 1.35 |
| 4.69 `reward_pct` | Z4 - Z2, another network [Z] | 4.21 | 2.98 | 2.43 |
| 2.55 `score_pct` | Z2 - Z1, block Z [Z] | 2.29 | 1.62 | 1.32 |
| 4.75 `score_pct` | Z4 - Z2 [Z] | 4.26 | 3.01 | 2.46 |

* Z3 - Z2 has SD 1.50 / 1.77 (reward / score) [Z]. **The SD with either new part is missing.** Planning uses 1.72. If the part makes training unstable, 4.69 is closer.
* For scale: one point of `reward_pct` is 22 percentage points on one achievement (100 / 22 per achievement).
* **Seeds:** 20 per gate, although EP-A names 10: with 10, only effects of 1.5 points or more are visible. Free ranges: **G5.1 train 202-221, evaluation 584-603; G5.2 train 222-241, evaluation 604-623** (offset 382). For 30 seeds, G5.2 takes 222-251 / 604-633. Tuning: 8000 and up. File names under `docs/experiments` and `output/`, readable result files and the documents show no use of these. LFS pointers could be checked by name only.
* **Same for all arms:** 999,424 env steps, one lane (Kaggle T4), the same tuning budget (P9). Every arm reports `params_total`, `params_deployed`, training time, env steps per second, `reward_pct` and `score_pct`. Tuning runs are not in the costs below; their number is not set.
* **Cost basis:** one Z2 run takes 0.118 GPU-hours [Z]. Costs are GPU-hours summed over runs. Two runs share one 2 x T4 session, so the quota (30 session hours per week [K]) is charged about half, plus start-up.

## G5.1: learned precondition model

**The agent.** Before each action, a predictor (X1, the owner's choice) gives for each action the chance that it succeeds now. This moves the policy's action scores up or down by a bounded, learned amount. **It reads** only the current observation, the agent's own past observations and actions, and the candidate action. It trains only on transitions the agent executed, inside the 1M steps (P4, P10). **The control** is GRU-TP without the predictor.

**Critical points**
* **No new information.** The predictor is computed from what the policy already sees. In TASK-017, trained world-model features equalled frozen random ones: +1.4 ± 1.2 at 1M steps [F]. The part can help only by learning faster: it reuses all past transitions, and it states the result per action.
* **Which control separates "learned preconditions" from "more parameters or features"?** A second arm with the same predictor, trained on success labels shuffled among attempts of the same action. It has the same method, inputs and training procedure and knows how often each action succeeds, but not when.
* **No hard mask.** X1 finds 6 of 53 successful iron collections and 38.8 % of the stone pickaxes [E]. A mask would forbid most of these successes. It would then never see the successes it needs to learn from. A bounded adjustment only makes them less likely, which is still a risk.
* **"Success" needs an owner ruling (P5).** The scorer's success rule is a hand-written table, for example "tree in front, then wood + 1" [S]. It was allowed for measuring only. As a training label or agent input it is game knowledge. The ruling on X1 covers its features, not this table. **Proposed instead:** an inventory or intrinsics count went up, or the class of the cell in front changed. Weak spots: a hit that does not kill counts as a failure, natural recovery counts as a success, and moves, sleep and no-op get no adjustment. X1's accuracy for this label is missing.
* **X1 in practice.** It adds 1,058,759 to 1,063,638 tree values to `params_total` (1,254,358 for the control) [X], and also counts as deployed. It is refitted 10 times per run on the CPU, outside JAX, and gives nothing before the first refit at 49,152 steps. It must be asked about 17 actions at every step.

| line | metric and rule | seeds, arms | detectable effect (SD 1.72 / 4.69) | a fail means | GPU-hours |
|---|---|---|---|---|---|
| **A1** | `reward_pct`: better than the control **and** better than the shuffled arm | 20 x 3 | 1.09 / 2.98 for each condition | No gain of this size shown. If only the shuffled condition fails, the gain is not due to learned preconditions | 130 to 137 |
| A2 | `reward_pct` **and** `score_pct`: better than the control | 10 x 2 | reward 1.54 / 4.21; score 2.29 / 4.26 | No large gain shown. A pass would not say why | 33 to 35 |
| A3 | Part at 901,120 steps not worse than the control at 999,424 by 1.0 `reward_pct`, **and** better than the control at 901,120 | 20 x 3 | passes at a true d of +0.09 / +1.98; second condition as A1 | No saving of 10 % of the env steps shown | 62 to 65 |

**"Equally well at lower cost."** Not testable on parameters or training time, unless the agent is made smaller; it is then no longer the same agent. Env steps to a fixed score can be tested (A3). But A3 breaks the `control` rule (same env steps), so the owner would have to change that rule. It also asks for more than A1. GRU-TP gains 13.0 points from 0.5M to 1M steps [D], so 10 % fewer steps cost about 13.0 x log2(999,424 / 901,120) = 1.9 points. The part must win these back.

**Cost.** The cost of an agent with X1 was never measured: **missing**. Assumption: 0.118 h for the agent, plus 2.33 to 2.46 h for the refits (recorded, Kaggle CPU, 3 threads [X]), plus 0.73 to 0.80 h for predictions (recorded time x 17 actions). This gives **3.2 to 3.4 h per run**, with the GPU waiting most of the time. Small batches, data transfer and evaluation would add to it. Fewer refits would cut it; by how much is not measured. A1 needs at least three weekly quotas.

**Recommendation: A1.** It is the only line whose pass supports the claim "learned preconditions help". The size asked for is realistic: the prediction head gave +2.16 ± 0.54 [R].
**Main weakness:** a fail is the likely result, because the predictor adds no information, and it would be expensive. So first run a labelled tuning-seed control with the simulator's true success (allowed by P3 as an upper bound, never counted). If even that does not help, do not start the gate.

## G5.2: open-loop proposal and verification

**The agent.** At a decision it proposes k actions. A learned check reads **the current observation, the recurrent state and the k proposed actions, once, before the first action**. If it accepts, all k actions are carried out. If it rejects, only the first is, and the agent decides again. **The control** is GRU-TP deciding at every step.

**Critical points**
* **One check, not one per step.** A check at every step reads new observations. That is closed-loop control with early stopping, not open loop, and it is not proposed.
* **The recurrent state is not updated during a commit.** The next decision updates it once, from the new observation and the executed actions. Updating at every step would run the encoder and GRU each time and lose most of the saving. The price is that the agent never uses what it passed on the way.
* **A check that always rejects is the control** and passes any "equally well" rule. So a floor on the share is needed: f = env steps carried out under accepted commits / all env steps, in the evaluation episodes.
* **A check that always accepts, or accepts at random, may do as well.** Then verification adds nothing. This needs its own arm: random acceptance at the share f measured for the same seed.
* **What the check predicts is not specified anywhere.** It must be fixed before the first run. It may learn only from executed commits (P4); a rejected proposal gives no label for actions 2 to k. Using X1 for this is untested: it was scored one step ahead only [E].
* **The loss from committing is missing.** No EP-A result with k > 1 was found; the only Craftax chunk runs have k = 1, and k = 4 was not run [F]. That agent is also too weak to reuse (23.90 at 1M steps [F]). Its evaluator misses achievements inside the last commit of an episode [C]; that must be fixed first.

**Cost that counts: decision work per env step** = multiply-adds of all network calls used to act (proposal and check, rejected ones included) / env steps, relative to the control. Counting calls alone would hide an expensive check. **Env steps per second is reported but has no line.** It depends on the hardware and includes the environment and the learning. In our batched code the network also runs for all environments as soon as one needs a decision. So a pass means "less decision work", not "faster training".

Decisions per env step are 1 - f + f / k. At f = 0.5 this is 0.75 for k = 2 and 0.625 for k = 4. A limit of 0.75 at k = 4 thus leaves 20 % extra work per decision for the check and the longer proposal.

| line | k | rule | seeds, arms | passes with 80 % power if the true d is at least (SD 1.72 / 4.69) | a fail means | GPU-hours |
|---|---|---|---|---|---|---|
| B1 | 4 | `reward_pct` not worse by 2.0; f >= 0.50; decision work <= 0.75 | 20 x 2 | -0.91 / +0.98 | Too much is lost, or too little is committed or saved | 4.7 to 7.1 |
| B2 | 2 | `reward_pct` not worse by 1.0; f >= 0.50; decision work <= 0.90 | 30 x 2 | -0.11 / +1.43 | Even the shortest commit loses too much, or saves too little | 7.1 to 10.6 |
| **B3** | 4 | B1, **and** `reward_pct` better than random acceptance at the same f | 20 x 3 | as B1; the check must gain 1.09 / 2.98 over random | As B1. If only the last condition fails, committing works but the check is not shown to help | 7.1 to 11.8 |

* f and decision work: mean over seeds, with 2 SE on the safe side (f - 2 SE >= 0.50; work + 2 SE <= the limit). Their spread is not measured, so the detectable effect is **missing**.
* The margins are choices, not measurements. 2.0 is just under the gain of the prediction head (+2.16 [R]); 1.0 is about half of it.

**Cost.** The cost per run was never measured: **missing**. Assumption: 1 to 2 times a Z2 run, 0.118 to 0.236 h. All three lines fit in one weekly quota.

**Recommendation: B3 with k = 4.** The gate names proposal **and** verification, and only B3 can fail on both. Four steps leave room to pay for the check; two do not leave much.
**Main weakness:** the line is set without knowing the loss from committing. If random commits cost less than about 1 point, no check can win the last condition, and B3 fails although committing works. If they cost far more, the margin is out of reach. A tuning-seed screening of k = 2 and k = 4 with random acceptance would show this before the owner fixes k; the rules allow it.

## What the owner has to decide

1. G5.1: line, seeds, and whether the generic success label is admissible under P5.
2. G5.2: line, seeds, k, margin, the floor on f and the limit on decision work.
3. Whether the two cheap tuning-seed checks run first (recommended). Their results may inform the lines, but only before the first gate run.

## Pre-check results (2026-12-29)

The two checks of point 3 above were run (40 runs, tuning seeds 8000-8009, 5.36 GPU-hours): [RESULTS.md](../2026-12-28_phase5_prechecks/RESULTS.md). **Still a proposal. The lines are the owner's decision and stay `to_set`.** The text above is unchanged; where numbers differ, this section is newer.

| check | label | mean d, `reward_pct` | SD of d |
|---|---|---|---|
| C1: the agent is told the true success of every action | **UNRESOLVED** | +0.14 (-1.35 to +1.62) | 2.35 |
| C2: commits of 2, random acceptance, f = 0.50 | **OUTSIDE** the 2.0 margin | -8.91 (-10.32 to -7.50) | 2.23 |
| C2: commits of 4, random acceptance, f = 0.50 | **OUTSIDE** the 2.0 margin | -13.48 (-14.90 to -12.06) | 2.24 |

In brackets: mean -+ 2 SE, n = 10. These are not EP-A results and not comparable with block Z or papers.

**Updated recommendation: set neither line for a gate run yet.**
* **G5.1: do not start A1 now.** The oracle did not show the gain that was its precondition. First repair the success label and repeat the oracle check.
* **G5.2: keep the form of B3, but do not start it yet.** A check must win back almost the whole loss. Show first, on tuning seeds, that a learned check can do that.

### Detectable effects with the measured SD

80 % power, 2.84 x SD / sqrt(n). The SDs come from stand-ins (true success, random acceptance). The SD with a learned predictor or check is still missing.

| SD of d | from | n = 10 | n = 20 | n = 30 |
|---|---|---|---|---|
| 2.35 `reward_pct` | C1 | 2.11 | 1.49 | 1.22 |
| 3.62 `score_pct` | C1 | 3.25 | 2.30 | 1.88 |
| 2.23 `reward_pct` | C2, k = 2 | 2.00 | 1.41 | 1.15 |
| 2.24 `reward_pct` | C2, k = 4 | 2.01 | 1.42 | 1.16 |

### G5.1

C1 HELPS would have been necessary, not sufficient: the oracle knows more than any predictor can, including the luck of the coming step. It is not NO HELP either, so the gate is not ruled out.

| line | what the results mean |
|---|---|
| **A1** | With 20 seeds it now detects a gain of 1.49, not 1.09. The oracle's mean gain is +0.14 and its upper end +1.62, so only a gain near the top of that range would be found. Detecting 1.09 takes 38 seeds, about 246 to 261 GPU-hours with the assumed X1 cost |
| A2 | Needs a true gain of 2.11 `reward_pct` and 3.25 `score_pct`. The oracle's `score_pct` **fell** by 4.59 +- 1.14 (SE). With this label a fail is to be expected |
| A3 | Needs d >= +0.49 against the control at full steps. With the 1.9 points that 10 % fewer steps cost (estimate above), the part must gain about 2.4 at equal steps. That is above the oracle's upper end |

**The label is a likely reason** (post hoc). It counts every hit on a zombie as a failure, also the killing one. The oracle agent killed zombies in 0.27 % of the episodes, the control in 23.09 %. That alone costs 1.04 `reward_pct`. A predictor trained on this label would learn the same.

**Next step for G5.1:** the owner rules on a success label that does not punish hits (P5). Then a new, pre-registered oracle check on fresh tuning seeds, read on its own and not pooled with this one. Twenty pairs cost about 5 GPU-hours, against 130 or more for A1. If it ends NO HELP, the G5.1 gate should not start as proposed.

### G5.2

| line | what the results mean |
|---|---|
| B1 (k = 4, margin 2.0) | Passes with 80 % power if the true d is at least -0.58. Random acceptance loses 13.48, so a check must win back about 12.9 points |
| B2 (k = 2, margin 1.0) | Needs a true d of at least +0.15 with 30 seeds. Random acceptance loses 8.91, so the agent would have to be slightly better than the control |
| **B3** (k = 4, B1 and better than random) | The last condition is no longer the problem: 1.42 points over random are detectable (assuming the same SD) and 13.48 were lost. The margin is, as in B1 |

* **The fear of "no room for a check" is settled for f = 0.5:** the loss is large, not small. A small loss would have left little for a check to win under B3.
* **A pass of the last condition alone would show little.** A check can beat random by many points and still lose far more than 2.
* **Floor on f:** random acceptance with p = 1 / (k + 1) gives f = 0.496 for k = 4, just under 0.50. The random arm of B3 must match the f of the check, so its p must be set from there. The loss at another f is not known.
* **Decision work:** 0.696 for k = 4 and 0.812 for k = 2 without a check. Under the limits, a check may cost about 75,000 (k = 4) or 102,000 (k = 2) multiply-adds per decision, against 872,960 for the control's network.
* **Cost:** B1 5.2, B2 7.6, B3 8.2 GPU-hours, plus the cost of the check, which is missing.

**Next steps for G5.2, on tuning seeds:**
1. Find out where the loss comes from: acting without looking, or learning from fewer decisions. The trained commit agents can be evaluated with acceptance 0, without new training. That gives a hint, not a clean split, because they were trained with commits. It needs a small evaluation tool; the parameter files are in the private output of the two Kaggle kernels.
2. Tell the agent which actions were executed, as this proposal planned. The pre-check did not, and may overstate the loss.
3. Specify what the check predicts, then screen one learned check at k = 2 and k = 4 against random acceptance at the same f. Fix in advance how much of the loss it must win back to justify the gate.

**The margin should not be widened just because the loss is large.** A margin of 10 points would no longer mean "equally well".

### What the owner has to decide now

1. Whether G5.1 waits for a repaired label and a second oracle check, and which label is admissible under P5.
2. Whether G5.2 waits for the screening of a learned check. k, margin, floor and limit can stay open until then.
3. Or whether to drop a part of the phase. That is an owner decision by ADR; these results do not force it.

## G5.2 screening (2026-12-30)

**Second version, 2026-12-30, after the 50 runs.** It replaces the first version of this section and the "Update 2026-12-30" at the top of this file, which were written before the runs. Next step 3 for G5.2 above is now done: [RESULTS.md](../2026-12-30_phase5_g52_screening/RESULTS.md). **Still a proposal. The lines are the owner's decision and stay `to_set`.**

**Recommendation: drop G5.2 in its present form. Set none of B1, B2, B3, and start no gate run.** The learned check won back nothing, and the loss is five to seven times the largest margin proposed. Dropping the gate needs an ADR by the owner.

Tuning seeds 8100-8109, `reward_pct`, 10 pairs, mean (mean -+ 2 SE). P0 decides at every step, R commits by a coin, L commits when a learned check predicts little harm. f is the share of steps under a commit.

| reading | k = 2 | k = 4 |
|---|---|---|
| 1. Does the check help? L - R | **TOO SMALL**: -1.532 (-2.613 to -0.452) | **TOO SMALL**: -0.112 (-1.015 to +0.792) |
| 2. Is the 2.0-point margin in reach? L - P0 | **OUTSIDE**: -10.485 (-12.063 to -8.906) | **OUTSIDE**: -14.395 (-15.492 to -13.298) |
| 3. Would a gate be worth running? L - P0 | **NOT JUSTIFIED** | **NOT JUSTIFIED** |
| 4. Share of the loss won back | -0.171 | -0.008 |
| f of L / of R, evaluation | 0.5070 / 0.5191 | 0.5022 / 0.5156 |
| acting work of L (P0 = 1) | 0.8449 | 0.7306 |

L commits slightly less often than R, so the difference in f does not explain the missing gain.

### What this means for the lines

"Needs" = true d for 80 % power, now with the SD of L - P0 measured here (2.50 for k = 2, 1.73 for k = 4).

| line | needs a true d of | measured d | expected result of a gate run | GPU-hours, now measured |
|---|---|---|---|---|
| B1 (k = 4, margin 2.0, 20 seeds) | -0.90 or more | -14.395 | fail on the margin | 5.7 |
| B2 (k = 2, margin 1.0, 30 seeds) | +0.29 or more | -10.485 | fail on the margin | 8.2 |
| B3 (B1, and better than random acceptance) | as B1, and L - R of 0.91 or more | -14.395; L - R = -0.112 | fail on both conditions | 8.9 |

* **More seeds do not change this.** The distance to the margin is far larger than the uncertainty.
* **The floor on f would also be at risk.** All lines ask for f - 2 SE >= 0.50. With these 10 seeds it is 0.495 (k = 2) and 0.481 (k = 4). The limits on decision work are met, for k = 4 only just: work + 2 SE is 0.749, the limit 0.75.
* **The margin should not be widened to fit the result.** 10 or 14 points worse is not "equally well".

### Why not simply a better check?

* **The check already does its job by its own measure.** Its predictions rank harm with a correlation of 0.55 (k = 2) and 0.65 (k = 4) on commits it did not select, and L's accepted commits have less harm than R's. This gave no reward.
* **The loss seems to sit mostly in learning.** With every commit rejected in the evaluation, L is still 9.78 (k = 2) and 13.99 (k = 4) points below P0. A check at acting time cannot repair that. This is a hint, not a clean split, because the agents then meet conditions they did not train in.
* **It does not follow that no check can help.** One harm label, one f, one budget and one learner were tried, and the learning rules work somewhat against L.

### If the owner prefers a redesign

It should be a new, pre-registered screening on fresh tuning seeds, not a change of this one. Suggested order; none of it is tested:
1. **First the learning.** Show that an agent trained with commits, but evaluated without them, comes within the margin of P0. If not, stop: no check can then reach the line.
2. **Then the check,** with a label tied to lost reward instead of disagreement. It may use executed commits only (P4).

### What the owner has to decide now

1. Drop G5.2 by ADR (recommended), or order a redesign.
2. If it is dropped: how Phase 5 is to be closed, because a phase closes only when every gate passes.

G5.1 is not affected by this screening.

## Sources

Paths are relative to `docs/experiments/` unless they start with `src/`. Values marked [Z], [H] and [X] were recomputed from the JSON files on 2026-12-28.

* [Z] `2026-12-26_phase1_final/results/Z/Z<1-4>__s<192-201>.json`: `reward_pct`, `score_pct`, `wall_seconds` (GPU-hours = `wall_seconds` / 3600), `params_total`
* [H] `2026-10-08_phase1_push/results/finalH/G4TP1__s<152-161>.json` minus `G4__s<152-161>.json`; the other blocks compared are A, B, C (same directory) and Z
* [R] `2026-12-26_phase1_final/RESULTS.md`
* [E] `2026-12-26_phase1_final/RESULTS_E1.md`
* [X] `2026-12-26_phase1_final/results/E1/X1__s<7400-7403>.json`: `tree_values`, `fit_seconds_total`, `predict_seconds_total`, `refit_rollouts`
* [D] `2026-10-25_data_scaling_reuse/RESULTS.md`, Q1 (4 tuning seeds)
* [F] `2026-09-30_phase1_model_families/README.md` (older recipe)
* [K] `2026-12-22_phase1_recovery/KAGGLE_COMPUTE.md`
* [S] `src/pipeline/predictor_scoring.py`, `EVENTS` and `succeeded`
* [C] `src/pipeline/epa_chunkppo.py`, docstring
* Rules: `docs/core/MASTER_GUIDANCE.xml` (phase 5, P1-P12, EP-A), `docs/DECISIONS/ADR-004_ROADMAP_AFTER_PHASE1.md`

GPU-hour formulas, with c = 0.1181 and x = 3.18 to 3.37 per run: A1 = 20c + 40x; A2 = 10c + 10x; A3 = 20c + (901,120 / 999,424) x (20c + 20x); B1 = 20c + 20y; B2 = 30c + 30y; B3 = 20c + 40y, with y = c to 2c.
