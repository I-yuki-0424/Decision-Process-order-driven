# Reward model with episode memory: results

**Update 2026-12-27 (TASK-20261226-048):** `F_sim_modelv3` and the TASK-041 cells it is compared with were rerun on a Kaggle T4. The conclusion holds: it stays below the control. For comparisons quote
[RESULTS_RERUN.md](../2026-12-26_phase1_final/RESULTS_RERUN.md).

Pre-registration: README.md (committed before the first head result; no amendment). Owner's PC, RTX 3060 Ti, jax 0.12.1, craftax 1.7.0,
`--xla_gpu_autotune_level=0`, 999,424 env steps per run, 256 eval episodes. Files: results/. Tuning and diagnostic runs only: no gate id,
nothing here is gate-eligible.

## Verdict

* **Acceptance test: FAIL.** `F_sim_model` with the new reward model reaches 46.92, the same-seed control C0 49.28 (difference -2.35;
  both seeds are below C0). The fully learned Dyna should not be run with this model.
* **It is a large improvement all the same:** the same cell with model v2 was 41.57 in TASK-041 (+5.35, both seeds up).
* **Neither explanation is the main cause.** Giving the model the *true* achievement vector barely helps (A), and the rare-event loss helps
  but not enough (B). With both, the model still predicts only 0.51 on true achievement steps. The larger remaining error is that the
  one-step model does not reliably predict *whether the action succeeds*.

## Acceptance test (reward_pct / score_pct)

| arm | protocol | seed 7100 | seed 7101 | mean | minus C0 | params_total |
|---|---|---|---|---|---|---|
| C0 (re-run here) | EP-A-tuning | 50.36 / 20.61 | 48.19 / 19.42 | 49.28 / 20.02 | - | 1,254,358 |
| **F_sim_model, model v3 with memory** | oracle-diag-factorial | 47.76 / 15.15 | 46.09 / 12.71 | **46.92** / 13.93 | **-2.60 / -2.10, mean -2.35** | 2,657,490 |
| F_sim_model, model v2 (TASK-041) | oracle-diag-factorial | 40.87 / 11.76 | 42.28 / 13.78 | 41.57 / 12.77 | -6.76 against its own C0 | 2,498,930 |
| F_sim_sim (TASK-041) | oracle-diag-factorial | 54.92 / 21.92 | 56.14 / 23.79 | 55.53 / 22.86 | +7.19 against its own C0 | 2,498,930 |

C0 in TASK-041 was 48.74 / 47.94 (mean 48.34). Against that older control the new cell would also fail (-1.42).

## Offline diagnostic: reward heads on held-out rollouts (last 30 % of training)

Each head is scored on the next real rollout before training on it. Events (r >= 0.5) are 4.4 % (13,059) and 4.6 % (13,674) of the steps.
"MSE ratio" = MSE / MSE of predicting 0 (lower is better, 1 = no better than 0). Values: seed 7190 / seed 7191.

| head | class | predicted reward on events | precision | recall | average precision | MSE ratio | mean MSE ratio |
|---|---|---|---|---|---|---|---|
| R_v2 | admissible | 0.396 / 0.370 | 0.681 / 0.686 | 0.358 / 0.320 | 0.547 / 0.521 | 0.646 / 0.665 | 0.655 |
| R_B | admissible | 0.494 / 0.454 | 0.734 / 0.753 | 0.485 / 0.433 | 0.666 / 0.646 | 0.540 / 0.553 | 0.546 |
| **R_mem** | admissible, selected | 0.518 / 0.509 | 0.749 / 0.779 | 0.522 / 0.501 | 0.687 / 0.690 | 0.521 / 0.512 | **0.517** |
| R_oracle | oracle-diag | 0.491 / 0.531 | 0.810 / 0.768 | 0.490 / 0.534 | 0.708 / 0.706 | 0.497 / 0.498 | 0.498 |
| R_oracle_v2 | oracle-diag | 0.407 / 0.396 | 0.705 / 0.668 | 0.385 / 0.362 | 0.564 / 0.533 | 0.632 / 0.662 | 0.647 |

The policy that produced the rollouts (plain GRU-TP) scored 48.97 / 48.76.

### Pre-registered reading

* **A (missing information): not supported as the main cause.** R_oracle_v2 - R_v2 = +0.02 on events (threshold 0.15). With the event head the
  true vector lowers the MSE ratio by 0.05. The missing history is a real but small part of the error.
* **B (rare events / smearing): below the threshold, but the largest single effect.** R_B - R_v2 = +0.09 on events (threshold 0.15), and the
  MSE ratio falls by 0.11 on average, in both seeds.
* **The memory works as a substitute for the true vector.** R_mem closes 61 % of the MSE gap between R_B and R_oracle (threshold one half;
  44 % and 75 % on the single seeds). A better memory can gain at most another 0.02 in MSE ratio with this trunk.
* R_mem has the lowest error of the admissible heads on both seeds, so it was the model of the acceptance test.

### Where the remaining error is (predicted reward per achievement, both seeds pooled; measurement only)

| achievement | events | R_v2 | R_B | R_mem | R_oracle |
|---|---|---|---|---|---|
| place_plant | 2423 | 0.85 | 0.89 | 0.92 | 0.91 |
| place_table | 2507 | 0.67 | 0.77 | 0.84 | 0.82 |
| wake_up | 1489 | 0.43 | 0.70 | 0.74 | 0.68 |
| make_wood_pickaxe | 2210 | 0.54 | 0.63 | 0.66 | 0.70 |
| collect_wood | 2580 | 0.37 | 0.55 | 0.61 | 0.60 |
| make_wood_sword | 1906 | 0.47 | 0.57 | 0.55 | 0.59 |
| place_stone | 1583 | 0.26 | 0.40 | 0.45 | 0.44 |
| place_furnace | 1633 | 0.30 | 0.43 | 0.45 | 0.47 |
| collect_drink | 1691 | 0.30 | 0.38 | 0.45 | 0.46 |
| collect_stone | 1922 | 0.19 | 0.24 | 0.34 | 0.32 |
| eat_cow | 2003 | 0.18 | 0.25 | 0.27 | 0.27 |
| collect_coal | 639 | 0.12 | 0.15 | 0.17 | 0.17 |
| make_stone_pickaxe | 386 | 0.12 | 0.16 | 0.17 | 0.21 |
| make_stone_sword | 571 | 0.12 | 0.18 | 0.14 | 0.17 |
| collect_sapling | 2461 | 0.13 | 0.11 | 0.13 | 0.12 |
| defeat_zombie | 279 | -0.01 | 0.01 | 0.02 | 0.01 |
| defeat_skeleton | 50 | 0.05 | 0.03 | 0.09 | 0.06 |
| collect_iron | 36 | 0.01 | 0.01 | 0.02 | 0.01 |

* collect_sapling is at its ceiling: the simulator grants it with probability 0.1, so 0.12-0.13 is the correct prediction.
* Crafting, placing, wood and stone have no such random draw at the action itself. Given the visible map, the inventory and the achievement
  vector they should be close to 1, yet R_oracle gives 0.17-0.82. This is a failure to learn the action's preconditions and effect, not
  missing history.

## Reading of the acceptance runs

* Observed: the largest losses against C0 are in late achievements with few examples. make_stone_pickaxe is 1 % / 0 % (C0 47 % / 41 %;
  simulator reward 64 % / 68 %), make_stone_sword 0 % / 0 % (C0 8 % / 4 %; simulator reward 66 % / 71 %), collect_coal 12 % / 12 %
  (C0 34 % / 37 %). The diagnostic predicts these events at only 0.14-0.17 of a reward of about 1. collect_stone and place_stone are also
  about 12 points below C0; most early achievements are at about the control level.
* A plausible mechanism, not tested: an event the model has hardly seen is predicted as worth 0, so half of the policy's updates teach
  that it is worthless, before the policy produces enough real examples to correct the model.
* On seed 7100 defeat_zombie is 71 % (C0 12 %). That one achievement adds about 2.7 reward_pct to the seed. Without it the failure would be
  larger, so the mean flatters the model. The score_pct gap (-6.1) is also wider than the reward_pct gap.

## What this does and does not show

* Shown (2 seeds, both agreeing in sign): missing episode history is not what mainly blocks the learned reward; an admissible memory
  recovers most of what the true vector offers; the improved reward model still costs score against no Dyna.
* Not shown: how much of the +5.35 over v2 comes from the memory, the event head or the use of the expected instead of a sampled reward. Only
  the selected head was run, as pre-registered. The v2 cell is from the earlier environment on the same GPU and was not re-run.
* Not tested: whether the precondition error comes from too few examples, too few model steps, or the trunk (a flattened CNN over the whole
  view).
* The heads were compared on the policy's own rollouts, not on imagined actions. In imagination the current policy also picks actions that
  are rarer in the data.

## Recommendation

Stop adding memory or loss changes to this one-step model: with this trunk R_oracle is the ceiling and it is far from sufficient. If Dyna
stays the route to G1.2, the next change has to be the model's dynamics part. The inventory error of TASK-041 (0.65 exact) points to the
same place. Two options, both to be pre-registered:

1. Predict the reward from (o, a, o') with o' the *predicted* next observation, plus the memory. The reward head then only has to recognise a
   completed event, and the precondition problem moves into the observation model, where every step gives a training signal. In
   `F_sim_model` this head would read the simulator's o', so passing that cell would be much easier and would no longer be evidence for the
   learned model. `F_model_model` would have to become the acceptance cell.
2. Redesign: a sequence world model (as in Dedieu et al. 2025) in place of the one-step CNN/MLP model.

## Tuning

**tuning not run: acceptance failed.** The learned Dyna runs (L6 at 2:1, L5 at 1:1, and their control C0, seeds 7200-7203) were conditional
on `F_sim_model` reaching the same-seed C0. It did not, on either seed:

| seed | C0 reward_pct / score_pct | F_sim_model v3 reward_pct / score_pct | difference |
|---|---|---|---|
| 7100 | 50.36 / 20.61 | 47.76 / 15.15 | -2.59 / -5.45 |
| 7101 | 48.19 / 19.42 | 46.09 / 12.71 | -2.10 / -6.71 |
| mean | 49.27 / 20.01 | 46.93 / 13.93 | **-2.34 / -6.08** |

(Computed from the unrounded result files; the acceptance table above averages rounded values, hence the 0.01 differences.)

**NOT QUALIFIED.** No arm has a tuning mean to hold against the qualification line of 56.5, because none was run. This is a consequence of
the failed acceptance test, not a measurement of L5 or L6.

* No run was started, failed or interrupted for this section, so there is no `results/tuning/` directory and no README amendment. Seeds
  7200-7203 remain unused; seeds 192-201 and 574-583 were not touched.
* Not shown: what L5 or L6 would score. `F_sim_model` uses the simulator's observations and only the learned reward.

## Implementation and checks

* `src/pipeline/epa_dyna.py`: `wm_version=3` with `wm_mem` (memory units, 0 = event head only) and `wm_pos_weight`, passed through
  `--dyna-kwargs`. Defaults unchanged. The model has 1,403,132 parameters (v2: 1,244,572), all in params_total.
* The learned mode makes no simulator call; the true achievement vector is used only in `scripts/run_reward_head_diag.py`.
* Tests: v1 and v2 (including the GRU-conditioned and hybrid modes) start from the same state and lower to exactly the same XLA program as a
  frozen copy of the TASK-041 module. On the CPU their curves and parameters were also equal bit for bit. On the GPU they are not, but
  neither is the old module against itself (one compiled program, two runs: up to 7e-5 in the curve), so the first version of this test,
  which compared trained values, failed on the GPU and was changed to compare programs. Also tested: the memory is
  causal, resets at termination and matches its step recursion; the event probability is calibrated.
* `python -m unittest tests.test_epa_dyna` on the PC: 19 tests OK (commit 8154287, GPU, 910 s).
* scip-neo4j `check_symbol_constraints`: init_model, model_forward, model_loss, model_eval, model_sample and DynaTrainer are ALLOWED. Callers
  checked by reading: scripts/run_epa_mini.py (unchanged) and tests/test_epa_dyna.py.
* No failed or OOM training runs. Not ingested into MLflow: the local store belongs to the main checkout.
