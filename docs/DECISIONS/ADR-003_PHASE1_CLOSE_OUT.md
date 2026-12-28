# ADR-003: Phase 1 Close-Out (G1.2 pursuit stops, interim report)

- **Status**: Approved
- **Date**: 2026-12-26
- **Authors**: User (Operator), recorded by Claude Code
- **Task**: TASK-20261226-048-phase1-final-and-interim-paper

---

## Context & Problem Statement

Gate G1.2 asks for a surpass of `MFRL_best` (`reward_pct` 55.49 / `score_pct` 16.77; Dedieu et al. 2025, Table 1) under EP-A at 1M env steps.
The other Phase 1 reference is `MFRL_4M_reimpl` (47.40 / 10.71; Dedieu et al. 2025, Table 1). **Caveat for both:** the paper uses the image
observation; our runs use the symbolic one.

Metrics below are `reward_pct` / `score_pct`; "+-" is as printed in the named file. Five routes toward G1.2 ended null or NO-GO.
Unless a line says otherwise, the numbers come from tuning seeds and are not gate evidence.

### 1. Capacity and recipe tuning (TASK-026, TASK-027)

* TASK-026 ([report](../experiments/2026-10-19_phase1_g12_tuning/PHASE1_RESULTS_REPORT.md), section 8.1): one-factor screen around GRU-TP,
  tuning seeds from 4000. Best tuning-seed mean among all configurations: `reward_pct` 48.93 (R5, width 512, seeds 4000-4003) against the stop
  line of 54.0, so no final block was run. **Evidence:** screen on 2-4 tuning seeds; it can only detect effects of about 2 reward or more.
* TASK-027 ([RESULTS.md](../experiments/2026-10-22_sample_efficiency/RESULTS.md)): no P5-clean lever moved reward. Best clean block J (EP-A,
  10 seeds 172-181): latent-prediction auxiliary 49.61 +- 0.55 / 19.88 +- 0.41; same-seed control GRU-TP 49.33 +- 0.35 / 19.01 +- 0.46; paired
  reward difference +0.28 +- 0.60. **Evidence:** pre-registered 10-seed final block. P5-contested arms of this task are not clean results and
  are not quoted here.

### 2. Data reuse inside PPO (TASK-028, TASK-043)

* TASK-028 ([RESULTS.md](../experiments/2026-10-25_data_scaling_reuse/RESULTS.md)), seeds 7000-7003, paired `reward_pct` against plain PPO:
  RP2 -4.31 +- 0.61, RP4 -32.81 +- 8.83, RP4e2 -5.38 +- 1.19. **Evidence:** 4 tuning seeds; the design also multiplied the optimiser steps,
  so it did not test reuse alone.
* TASK-043 ([RESULTS.md](../experiments/2026-12-22_reuse_equal_steps/RESULTS.md)), optimiser steps unchanged, seeds 7300-7303:
  RE2 - C0 = -2.91 +- 0.56 `reward_pct` (47.60 +- 0.60 against 50.51 +- 0.39). **Evidence:** paired, n = 4, pre-registered rule; scope is K = 2
  and this PPO+GRU learner.

### 3. Learned one-step Dyna (TASK-041)

* [RESULTS.md](../experiments/2026-11-25_dyna_g12/RESULTS.md), seeds 7100-7103: learned-model arms L2 43.71 +- 0.23, L3 43.68 +- 1.54,
  L4 41.80 +- 0.81, L1 37.81 +- 1.97, against the control C0 48.76 +- 0.76. The qualification line (56.5) was missed by every candidate.
  The oracle arms (true simulator, upper bounds only) reach 56.90 +- 0.95 (1:1) and 60.53 +- 1.42 (2:1). **Evidence:** 4 tuning seeds per arm.
* **Provenance:** TASK-041 has incomplete provenance (no evaluator commit) and is being rerun in TASK-20261226-048. The interim paper may
  therefore carry other values.

### 4. Reward model with episode memory, and the horizon-1 oracle limit (TASK-044, TASK-046)

* TASK-044 ([RESULTS.md](../experiments/2026-12-22_reward_memory/RESULTS.md)), seeds 7100-7101: acceptance test **FAIL**. `F_sim_model` with the
  new reward model 46.92 `reward_pct` against the same-seed control 49.28 (difference -2.35). **Evidence:** 2 seeds, same sign; oracle
  diagnostic arm.
* TASK-046 ([RESULTS.md](../experiments/2026-12-23_predictor_ab_oracle_limits/RESULTS.md)), E3 **NO-GO**: best gated oracle configuration
  54.36 `reward_pct` against the line 56.5 (seeds 7400-7403). **Evidence:** tested at horizon 1 only, with the simulator as model; by the
  pre-registered rule this closes learned-model imagination for Phase 1. It is a decision fixed in advance, not a proof for longer horizons,
  and the file records a possible lane offset as the main open doubt.

### 5. Off-policy recurrent Q-learner (TASK-047)

* [RESULTS.md](../experiments/2026-12-26_offpolicy_recurrent/RESULTS.md), **NO-GO** at stage 1, seeds 7500-7501: best configuration Q2
  36.43 / 7.94 against the lines 54.0 and 16.77; the PPO control C0 has 49.47 / 20.58 on the same seeds. **Evidence:** 2 seeds, one untuned
  learner. It has none of the architecture's own parts, so it says nothing about the proposed architecture.

## Decision Outcome

Owner decision of 2026-12-26:

1. The pursuit of G1.2 stops. G1.2 is recorded as **not reached**; its threshold and reference values are not changed.
2. Phase 1 is closed out with an interim report. The programme moves on afterwards; the claim of the next phase is efficiency and the
   architecture's own parts (learned precondition model, open-loop proposal and verification), not a higher Craftax score.
3. `current_phase` and every gate definition stay unchanged; the owner edits them after reading the report.

## Consequences

* The final gate block Z uses the reserved seeds 192-201 / 574-583 once.
* No further G1.2 run.
* Owner decisions still open:
  * the G1.1 ruling (does GRU-TP's second-attempt pass close the gate?);
  * `rs0` (the reward coefficient) under P5;
  * the roadmap edit that follows this ADR.

## Outcome (added 2026-12-27; the decision above is unchanged)

* Block Z: G1.0 and G1.1 relations met, **G1.2 not met** on reward ([RESULTS.md](../experiments/2026-12-26_phase1_final/RESULTS.md)).
* The TASK-041 values in section 3 and the `F_sim_model` value in section 4 are the old ones. The rerun values are in
  [RESULTS_RERUN.md](../experiments/2026-12-26_phase1_final/RESULTS_RERUN.md); the conclusions used here hold.
* The interim report is `docs/Latex/phase1_interim/phase1_interim.pdf`, tag `phase1-interim-v1`
  ([TAG.md](../experiments/2026-12-26_phase1_final/TAG.md)). The three owner decisions above were still open on 2026-12-27.
* **2026-12-28:** the owner took all three, see [ADR-004](ADR-004_ROADMAP_AFTER_PHASE1.md).
