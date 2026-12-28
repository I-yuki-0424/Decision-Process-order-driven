# Phase 1 status (2026-12-22, closed out 2026-12-23)

**Update 2026-12-28:** owner rulings in [ADR-004](../../DECISIONS/ADR-004_ROADMAP_AFTER_PHASE1.md): G1.1 passes, `rs0` is not admissible under P5, and Phase 1 ended as not reached (G1.2). The current phase is Phase 5. Open rulings named below are closed, except the map memory.

**Update 2026-12-27:** Phase 1 is closed out by [ADR-003](../../DECISIONS/ADR-003_PHASE1_CLOSE_OUT.md) (TASK-20261226-048); `current_phase` and the gate definitions are unchanged.
Interim paper: [phase1_interim.pdf](../../Latex/phase1_interim/phase1_interim.pdf). Final block Z, EP-A, seeds 192-201 / 574-583 (used up), `reward_pct / score_pct`, [RESULTS.md](../2026-12-26_phase1_final/RESULTS.md):
G1.0 **pass** (47.10 +- 0.33 / 16.68 +- 0.49), G1.1 **pass** (49.26 +- 0.40 / 18.57 +- 0.57; third registered block, owner ruling open), G1.2 **fail** on reward (49.30 +- 0.54 / 19.71 +- 0.58; mean - 2 SE 48.22 against 55.49).
The paper and its evidence are fixed by the tag `phase1-interim-v1` ([TAG.md](../2026-12-26_phase1_final/TAG.md)). The tables below describe the state before this block.

**Update 2026-12-26:** the owner stopped the pursuit of G1.2 (not reached) and Phase 1 is being closed out with an interim report, see [ADR-003](../../DECISIONS/ADR-003_PHASE1_CLOSE_OUT.md) (TASK-20261226-048).

**Update 2026-12-26:** the off-policy recurrent Q-learner was tried as a G1.2 baseline in TASK-20261226-047 and stopped at stage 1 (NO-GO, best 36.43 / 7.94, tuning seeds); see
[RESULTS.md](../2026-12-26_offpolicy_recurrent/RESULTS.md). The gate table in section 8 is unchanged: G1.2 is not passed, G1.1 waits for the owner's ruling.

**Update 2026-12-25:** the next step in section 8 was carried out in TASK-20261223-046; its result and the new next step are in [RESULTS.md](../2026-12-23_predictor_ab_oracle_limits/RESULTS.md).

Scope: TASK-20261222-042. Protocol EP-A (Craftax-Classic, symbolic 1345-d, 999,424 env steps) unless labelled. Metrics are
`reward_pct / score_pct`. Each number names its source file. Short names:

* `T025` = `../2026-10-08_phase1_push/RESULTS.md`
* `T026` = `../2026-10-19_phase1_g12_tuning/PHASE1_RESULTS_REPORT.md`
* `T027` = `../2026-10-22_sample_efficiency/RESULTS.md`
* `T028` = `../2026-10-25_data_scaling_reuse/RESULTS.md`
* `T041` = `../2026-11-25_dyna_g12/RESULTS.md`
* `ROADMAP` = `../../core/MASTER_GUIDANCE.xml`; `STATE` = `../../core/STATE.yaml`

Summary: Phase 1 is open. G1.2 fails on reward only. G1.1 has a pass that waits for the owner's ruling. **Section 8 has the outcome of the
recovery and the next step**; sections 1-7 describe the state before its two experiments, except where a line is marked 2026-12-23.

## 1. Gates

References (ROADMAP, Dedieu et al. 2025 Table 1, image observation): `MFRL_4M_reimpl` 47.40 / 10.71 (4.0M parameters),
`MFRL_best` 55.49 / 16.77 (55.6M). "Surpass" means mean - 2 SE over 10 seeds is above the reference. Our runs use the symbolic
observation, not the image (caveat in T026 section 7).

| gate | requirement | status | evidence |
|---|---|---|---|
| G1.0 | >= 42.7 / 9.6 | **pass** | baseline G4 45.42 +- 0.30 / 15.48 +- 0.27, 20 seeds (STATE TASK-024; T026 section 2) |
| G1.1 | > 47.40 / 10.71, `params_total` <= 4.0M | **passed by GRU-TP on its 2nd pre-registered block; owner ruling not recorded** | block I: 48.72 +- 0.36 / 18.82 +- 0.58, 1,254,358 parameters. First block A missed the reward line by 0.02 (47.38). (T025 section 1) |
| G1.2 (closes the phase) | > 55.49 / 16.77 | **fail, on reward only** | GRU-TP+LP, block J: 49.61 +- 0.55 / 19.88 +- 0.41 (T027 section 5). Reward mean - 2 SE is 48.52; needed > 55.49. Score passes. |
| G1.S | EP-B screening | not run in the Phase-1 push | T026 section 2 |

The best arms that are contested under P5 (reward coefficient on the health terms) also fail G1.2: 52.21 +- 0.61 on block J and
53.10 +- 0.47 on block K (T027 section 5). They are not gate eligible in any case.

## 2. Cause

| claim | evidence level | numbers and source |
|---|---|---|
| The gap is sample efficiency at 1M steps | **measured** (diagnostic, not EP-A) | 0.5M 35.42, 1M 48.46, 2M 60.41, 5M 67.46 (4 seeds each, T028 Q1). On CPU, 2M gave 57.66 (2 seeds, T026 section 8.2). |
| More policy-fresh data at the same real steps closes it | **tested by intervention**, upper bound only | oracle Dyna 56.90 at 1:1 and 60.53 at 2:1, control 48.76 (T041). Uses simulator branching (P3): **never a gate**. |
| Knob tuning does not close it | **tested twice, null** | TASK-026 (T026 section 8.1) and TASK-027 (T027 section 1, P5-clean levers). |
| The admissible (learned) Dyna fails on the world model | **tested** | learned Dyna 37.81 to 43.71, 5 to 11 reward below the control (T041). |
| The reward model is the dominant error, the observation model second | **tested**, 2 seeds | horizon-1 factorial (T041): sim/sim 55.53; learned obs 49.83; learned reward 41.57; both learned 43.24. |
| Why the reward model fails: achievements pay once and the observation does not show which are done | **tested 2026-12-23: not the main cause** (section 8) | predicted reward on true achievement steps 0.30-0.38 (T041). Competing account: the reward head is under-trained on rare events. |
| The iron-tool and diamond tier is a separate limit | observed | still 0 % at 5M (T028 Q3). |

"Sample efficiency" describes where the gap is at 1M. It does not say which learner change removes it.

## 3. Proposals

| proposal | state | notes |
|---|---|---|
| Reward model with episode memory | executed, **failed** (TASK-044, section 8) | Acceptance test from T041: the factorial cell "simulator obs, learned reward" must reach the control before any full Dyna run. |
| Data reuse at unchanged optimiser steps | executed, **failed** (TASK-043, section 8) | TASK-028's replay arms were confounded: K times more optimiser steps per update (T028, re-reading section). |
| Off-policy learner with a high update-to-data ratio | **not executed** | More reuse inside PPO hurt: 8 epochs 41.18 vs 48.83 (T026 R7). The replay form of TASK-028 was unstable (T028 Q4). Neither tests a real off-policy learner. |
| Image modality | **not executed** | Unlikely to help, by reasoning and not by measurement: the gap is data per step, and pixels add a perception task on top of a symbolic observation that already gives the map and inventory. T026 section 7 says our modality may be the easier one. It would also cost more compute. |
| Width 768 with rs0 (lead) | tuning seeds only; **final block not executed** | 54.35 +- 0.45 / 23.75, 4 seeds 5000-5003, 7.34M parameters (T027 section 4). P5-contested; the width response is non-monotone; screening gains shrank on fresh seeds before. A lead, not a result. |
| TASK-021 Kaggle TPU tuning | **not executed** | STATE: `queued`. |
| Learned Dyna (models v1, v2, horizon 4, GRU-conditioned) | executed, failed | T041. |
| Latent-prediction auxiliary (LP) | executed, no reward gain | +0.28 +- 0.60 vs the same-seed control (T027 section 5). |
| Replay of old rollouts (TASK-028 form) | executed, failed | T028 Q4. |

## 4. Opinion on the MoE structure of ALUMINUM

Source, read only: `~/projects/ALUMINUM/docs/proposed/MOE-v1.md` and `MOE-v2.md`. The numbers here are rates in its own Minecraft
simulator, not in Craftax.

**Structure (MOE-v2).** A rule planner, or an XGBoost copy of it, reads the pack and the goal (plus target distances and a stall
count) and picks one small PPO expert per item: 15 item experts plus `move` and `unstick`, about 40k parameters each.

**Facts.**

* The router is trained on labels from hand-written rules. Rules and XGBoost score within sampling noise of each other.
* The chain to the iron pickaxe reaches 0.96 (placed ore) and 0.90 (natural), against 0.03 in v1 (placed).
* The gain came mainly from the privileged target scan (coal 0.65 -> 1.00, raw_iron 0.20 -> 0.95) and the stall reflex
  (+21 and +25 points). Per-expert action masks and router data fixes also moved the chain (MOE-v2 section 4).
* Each expert has its own step budget and standardised start distribution.
* Its "What this does not show" section says there is no monolithic control: "the split is better" is **not shown**.

**Verdict for DPOD Phase 1: not admissible, and not aimed at our gap.**

* The catalogue of `needs` and the rules are a tech tree (P5).
* Per-expert budgets and start distributions break the 1M-step total and "environment unchanged" (EP-A, P10).
* The target scan is privileged information (P3).
* A purely learned gate over experts would avoid the first point but adds capacity, and capacity is not the limit seen here:
  width x2 gave no reward gain (TASK-026: 512 wide, 48.93 vs 48.83, T026 section 8.1; TASK-027, T027 section 1). The P5-contested
  width lead in section 3 is unconfirmed. Splitting 1M steps between experts would also leave each expert less data
  (reasoning, not measured).
* This repository's TASK-20261106-040 review already requires a monolithic control and env steps summed over all experts for
  such a design (STATE).

**What transfers.** "Visibility, not the learner, was the limit" is the same class of failure as our reward model: achievement
history is not in the observation. The reward-memory experiment (TASK-044) tests that directly. If it fails, the hypothesis in
section 2 loses support and the rare-event account moves up.

## 5. Critical review

* "The scores are insufficient" is right but narrower than stated: of the three gates run, only `reward_pct` on G1.2 is short.
  Score already passes G1.2; G1.0 passes; G1.1 waits for a ruling.
* A Dyna gain is extra compute (more updates on generated data), not parameters and not "accuracy without scaling". The model's
  parameters still count in `params_total` (T041 caveats).
* The oracle numbers (56.90, 60.53) show that data of the right kind would be enough. They do not show that a learned model can
  supply it.
* The distance is large: about +7 reward beyond the best clean arm on the mean needed (T027 section 7). Small tuning-seed gains
  have repeatedly vanished on fresh seeds (T027 section 7).

## 6. Open owner decisions

1. **G1.1:** does GRU-TP's pass on the second pre-registered block close G1.1? The roadmap defines no retry rule.
2. **P5 and rs0:** is zeroing the +-0.1 health terms in the training reward admissible? Without an amendment, no rs0 arm counts.
3. **BOTSYSTEM:** TASK-20261101-030, TASK-20261102-032, TASK-20261102-033 and TASK-20261103-034 are `in_progress` and have had no
   commit under their ids since 2026-11-06 (`git log --all`; the latest is 2026-11-03). Confirm whether they are still live.
   Their entries were left unchanged.
4. **Kaggle:** replace or reshape the `kaggle/main` record (`KAGGLE_COMPUTE.md`, options A and B).

## 7. Management tools on 2026-12-22

* **MLflow** (`mlflow_local/mlflow.db` in the main checkout, read with `sqlite3`): experiment `phase-1` held 287 finished runs,
  all from `push_t026`, `scaling_t028` and `dyna_t041`, and 6 failure records; `side-botsystem` held 58 runs, 40 killed and 18
  still in `RUNNING`. Earlier Phase-1 runs (for example `push_t025`) were not in the store at that time.
* **VPS bare Python:** `import jax` and `import mlflow` fail (`ModuleNotFoundError`), so the training and MLflow tools do not
  run there. `yaml` imports.
* **Git LFS** for `output/`: works again, with the Hugging Face credential registered (as stated in the recovery plan; no LFS
  transfer was tried in this task).
* **STATE.yaml structure:** TASK-030, -031, -032 and -033 sit under the `hazards:` key, not `tasks:`, so a YAML reader does not
  see them as tasks. Not moved here.
* **Stale text in old entries** (left as written): blockers that mention a missing WSL2 or `~/dpodvenv` on the PC predate the
  rebuilt PC lane.
* **PC compute** (`PC_COMPUTE.md`): the lane is rebuilt (`scripts/pc/dpod_pc.sh`, WSL Ubuntu-24.04, RTX 3060 Ti, jax 0.12.1).
  Unit tests 35 OK; the GRU-TP 1M-step timing control took 341 s of training on the GPU (diagnostic only). One GPU job at a time.
* **Kaggle compute** (`KAGGLE_COMPUTE.md`): **"Kaggle does not work"**. The broker refuses `kaggle/main` with
  `bad_token_format`; no Kaggle command ran and there is no smoke result.

## 8. Closing section (2026-12-23)

**No final block was run.** No arm qualified and Kaggle does not work, so the recovery ends with a redesign proposal
(`REDESIGN_PROPOSAL.md`). Seeds 192-201 / 574-583 are unused.

**What was tested** (tuning seeds, no gate id)

| test | result | verdict |
|---|---|---|
| Data reuse, K = 2, same number of optimiser steps (TASK-043) | -2.91 +- 0.56 against the paired control, 4 seeds (47.60 vs 50.51) | reuse closed for this PPO+GRU learner |
| Reward model with episode memory (TASK-044), simulator observations | 46.92 vs 49.28 for the same-seed control, 2 seeds; the old model had 41.57 | acceptance failed; full learned Dyna not run |
| Why the reward model fails (TASK-044 diagnostic) | MSE ratio 0.655 old, 0.546 rare-event loss, 0.517 plus memory, 0.498 with the true achievement vector | neither missing history nor rare events is the main cause; the model does not learn when an action succeeds |

Also done: rule and leak audit (no leak or oracle use in the G1.0 / G1.1 evidence), PC lane rebuilt, ineligible files removed, MLflow store restored.

**Gates (unchanged)**

| gate | status | numbers |
|---|---|---|
| G1.0 | pass | 45.42 +- 0.30 / 15.48 +- 0.27 |
| G1.1 | passed on the 2nd pre-registered block; **owner ruling open** | 48.72 +- 0.36 / 18.82 +- 0.58 against `MFRL_4M_reimpl` 47.40 / 10.71 |
| G1.2 | **fail, on reward** | best clean block 49.61 +- 0.55 / 19.88 +- 0.41 against `MFRL_best` 55.49 / 16.77 |
| G1.S | not run | - |

(References: Dedieu et al. 2025 Table 1, image observation; ours is symbolic.) `current_phase` stays 1.

**MLflow (2026-12-23).** All 14 result files of TASK-043 and TASK-044 were already in the store; a repeated ingest added 0 runs. `report summary` shows no
UNREGISTERED row. The PC timing runs stay out, as `PC_COMPUTE.md` states.

**Next step (exactly one):** the owner decides whether to authorise stage 1 of TASK-20261222-045: two runs on the PC, about 3.5-5 h (estimate), with a
fixed stop line. It tests whether the world model was only under-trained or needs the new architecture. It does not need Kaggle or the open rulings.
