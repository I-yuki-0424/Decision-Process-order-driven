# ADR-004: Rulings on G1.1 and rs0, and the roadmap after Phase 1

- **Status**: Approved
- **Date**: 2026-12-28
- **Authors**: User (Operator), recorded by Claude Code
- **Task**: TASK-20261228-049-roadmap-after-phase1
- **Follows**: [ADR-003](ADR-003_PHASE1_CLOSE_OUT.md), which left these three decisions open

---

## Context

Values are `reward_pct` / `score_pct` under EP-A. The references (Dedieu et al. 2025, Table 1) use the image observation, our runs the symbolic one.
Source for block Z: [RESULTS.md](../experiments/2026-12-26_phase1_final/RESULTS.md).

## Decision 1: G1.1 passes

GRU-TP (`gru256+ln+skip+tp1`, `params_total` 1,254,358) passes G1.1. The line is mean - 2 SE above 47.40 / 10.71 with at most 4.0M parameters.

| registered gate block | mean - 2 SE | line met |
|---|---|---|
| A (first) | 47.38 / 17.17 | no, reward short by 0.02 |
| I (second) | 48.01 / 17.67 | yes |
| Z (third) | 48.47 / 17.44 | yes |

* **Why:** the gate text does not limit the number of attempts. The configuration was unchanged, every block used new seeds and was registered before
  its runs, and the last two passed.
* **Condition:** every statement of this pass names the failed first block.
* **Scope:** this gate only. No general rule for repeated attempts follows.
* **It does not mean** that GRU-TP is better than the agent of the reference paper (different observation and network), and it says nothing about the
  proposed architecture, which GRU-TP does not contain.

## Decision 2: rs0 is not admissible under P5

`rs0` removes the +-0.1 health terms from the training reward (`rew_small` = 0). Coefficients between 0 and 1 raise
the same objection but were not ruled on separately.

* **Why:** P5 forbids reward shaping beyond the environment reward, and EP-A requires the reward to be unchanged.
* **Cost:** no gate result is lost. The best `rs0` arm has a mean - 2 SE of 52.16 `reward_pct` on its best block (K), under the G1.2 line of 55.49
  ([RESULTS.md](../experiments/2026-10-22_sample_efficiency/RESULTS.md)).
* **Effect:** existing `rs0` results stay stored as labelled diagnostics and count toward no gate. New ones are allowed only as labelled diagnostics.

## Decision 3: the roadmap

* **Phase 1 ends as `ended_not_reached`.** G1.2 is not reached. Its threshold and the reference values stay unchanged. The rule that a phase closes only
  when every gate passes also stays; it now says that only the owner can end a phase without that, by an ADR, and that this is not a pass.
* **Phase 5 is added and becomes the current phase.** It tests the two parts named in ADR-003: a learned precondition model (G5.1), and open-loop
  proposal with verification (G5.2). Each is compared with the same agent without the part.
* **Phases 2 to 4 stay locked and unchanged.** The new phase has the free id 5, so that no gate id in older files changes its meaning. Ids are names, not
  an order.

Alternatives not taken:

* **Go to Phase 3 as written.** G3.1 needs a mean of 49.9 `reward_pct` with four committed actions. GRU-TP has 49.26 when it decides at every step, so the
  agent starts below the line and the effect of the part could not be read. Phase 3 also has no gate for the precondition model.
* **Leave the roadmap as it is.** The pursuit of G1.2 has stopped, so Phase 1 could never close and every later phase would stay locked.

## Still open

* **The lines of G5.1 and G5.2**, the number of seeds and the commit length. The owner sets them in the roadmap before the first gate run. They are marked
  `to_set` and must not be invented.
* **A map memory under P5.** Needed only before a candidate uses one.
* **PC against Kaggle.** Whether oracle arms score differently on the two machines is unresolved, so all arms of one comparison run on one lane.

## Consequences

* Changed: `docs/core/MASTER_GUIDANCE.xml` (v12), `docs/core/STATE.yaml`, `CLAUDE.md`. Dated pointers: ADR-003 and the Phase 1 `STATUS.md`.
* The interim paper and the tag `phase1-interim-v1` are not changed. They describe the state before these rulings.
* Before the first Phase 5 run: `src/pipeline/epa_harness.py` writes `phase=1` into every result file. It needs a phase option first, or Phase 5 runs would
  be filed under Phase 1. Not changed here, because this task edits documents only.
* **Added later on 2026-12-28 (TASK-20261228-050):** `run_epa_mini.py` has `--phase` and refuses `rs0` in a final EP-A run; `run_epa_rq.py` still writes
  phase 1. Candidate lines for G5.1 and G5.2 are in [PROPOSAL.md](../experiments/2026-12-28_phase5_lines/PROPOSAL.md), not decided.
* **Added on 2026-12-29 (TASK-20261228-051):** two pre-checks on tuning seeds were run, no gate run ([RESULTS.md](../experiments/2026-12-28_phase5_prechecks/RESULTS.md)).
  The lines are still `to_set`; PROPOSAL.md now recommends setting neither for a gate run yet.
* **Added on 2026-12-30 (TASK-20261230-052):** a tuning-seed screening of a learned check for G5.2 is done, 50 runs
  ([RESULTS.md](../experiments/2026-12-30_phase5_g52_screening/RESULTS.md)). The check won back nothing of the loss from committing, and the agent stays
  10.5 (k = 2) and 14.4 (k = 4) points of `reward_pct` below the control. PROPOSAL.md recommends dropping G5.2 in its present form. Not decided; the
  lines are still `to_set`.
