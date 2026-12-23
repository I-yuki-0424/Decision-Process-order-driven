# E3 discard rule as implemented (`im_gate`), and its leak review

TASK-20261223-046, E3. The binding definitions are in [README.md](README.md), section E3; this file states what the code does.
Code: `src/pipeline/epa_dyna.py` (`gate_rules`, `seen_*`, `ppo_terms_weighted`, `DynaTrainer(im_gate=...)`). Tests: `tests/test_epa_dyna.py`
(`TestGateRules`, `TestGateLoss`, `TestGateUnchanged`). Simulator facts below were read from the source of craftax 1.7.0.

**Status:** upper-bound control. The simulator is branched (P3) and the gate names hostile mobs (P5). Never EP-A, never gate evidence.

## Option

`im_gate` in `""` (default, nothing changes), `"adj"`, `"view"`. A gate is accepted only with `model="oracle"` and `im_h=1`. In `run_epa_mini.py`:
`--dyna oracle --dyna-kwargs '{"im_h": 1, "im_gate": "adj", ...}'`, arm name `...+dyna_oracle+gateadj` or `+gateview`. The protocol label must still contain `oracle`.

## Definitions

An imagined step starts at a visited real step: its observation `o`, the action `a` sampled from the current policy, and four stored booleans.

**The agent moves** if `a` is LEFT, RIGHT, UP or DOWN (1-4), the agent is not asleep (last entry of `o`), and the target cell is free. The target is blocked if
it is water, stone, tree, coal, iron, diamond, table, furnace, plant, ripe plant or a cell beyond the border, or if it holds a zombie, cow or skeleton.
Lava can be entered. An arrow does not block: the simulator keeps arrows out of its occupancy map.

**Rule (a), unseen terrain:** the agent moves, and the 7 x 9 view around the target cell holds at least one cell not yet seen in this episode.

* The map memory `seen` is one boolean per cell of the world plus the border strip that a view can reach (70 x 72). **Cells beyond the border are ordinary cells**
  (README): the first time a border row comes into view counts as unseen, because the agent cannot know in advance where the world ends.
* It holds only views the agent really had: the first view of the episode, then the view after every executed step. Imagined steps never write to it. It is
  carried across rollouts. When a step ends an episode it is cleared, and the first view of the new episode is added.
* Before every real step four booleans are stored: would the view one cell LEFT / RIGHT / UP / DOWN hold an unseen cell. If the target lies beyond the border the
  boolean has no meaning and is never used, because that move is blocked.
* The code indexes `seen` with the simulator's absolute position. That equals the README's "position relative to the episode start": the set only answers "seen
  before or not", which does not depend on the origin, and nothing but the agent's own movement changes its position.

**Rule (b), hostile mob** = zombie, skeleton or arrow flag in the current observation.

* `adj`: in the 3 x 3 block around the agent, or, if the agent moves, in the 3 x 3 block around the target cell. A blocked move leads nowhere and adds no second block.
* `view`: anywhere in the 63 cells in view.

**Discarded = (a) or (b).** Both gates contain rule (a).

**Weights.** A kept row has weight 1, a discarded row 0. Every mean in the imagined PPO loss (policy, value, entropy; also the reported KL) and the mean and standard
deviation of the advantage normalisation are taken over kept rows. Nothing is replaced. The number of optimiser steps stays the same, so a gated minibatch is
an average over fewer rows. A minibatch without kept rows gives loss 0 and gradient 0; Adam then still applies its running momentum for that step.

**Reported per run** in `dyna_diag`: `gate_a` (rule (a) fires, with or without (b)), `gate_b`, `gate_both`, `gate_kept`, so kept = 1 - a - b + both. Each has 10 bins over
training, averaged only over updates with imagination (`null` = a bin without any), and `*_mean` over all such updates. `gate_effective_ratio` = kept
imagined : real transitions, per update after imagination has started.

### Differences from the simulator's own movement

"The agent moves" is decided from `o`, not from the simulator's next position. `test_rollouts_match_brute_force` compares both on real rollouts: rule (a) equals "the
position changed and the new view holds an unseen cell" on every step that did not end an episode. Known differences:

* A step that ends the episode has no comparable next position. The rule is applied to it as to any other step. **Walking into lava next to unseen terrain is therefore
  discarded**, although the death itself would be predictable; with only seen cells around, it is kept.
* The simulator tests "is the target lava" with an index that wraps around at the border. A move beyond the top or left border with lava in the wrapped cell would
  be executed there (and kills the agent); the rule calls it blocked. The transition is then kept. This needs lava at the opposite world edge.

## Leak review

### What the simulator still supplies to a kept transition

The claimed predictor knows the current observation, the action and the map memory. A kept transition is still one real sample of the simulator, including:

| supplied by the simulator | could the predictor know it? | direction of the bias |
|---|---|---|
| random cow moves | only the distribution | favours the oracle: exact next view instead of a blurred or guessed one. A sample, not a foresight: the policy cannot use it before acting |
| mobs that walk into view from outside; under `adj` also all moves of non-adjacent hostile mobs | no | favours the oracle: learns the value of threats a predictor would miss |
| spawns (zombie and skeleton more than 9 cells away, cow more than 3; Manhattan distance), despawns | no, only a rate | favours the oracle; in one step only a cow can appear well inside the view |
| damage: an arrow from outside the view or, under `adj`, one not adjacent | no; an arrow moves one cell per step, so it must be next to the agent's cell after the move to hit, which `adj` covers | about none for arrows and zombies: both must be adjacent after the agent's move, and mobs that attack do not move in the same step |
| health of a cow that is hit (3 hidden points) | only with a memory of earlier hits | favours the oracle: the step on which a cow is eaten, and its reward, is right |
| hunger, thirst, fatigue, recovery counters (hidden floats) | in principle by counting steps, not from one observation | favours the oracle: exact timing of the changes of food, drink, energy, health, and of the +-0.1 reward |
| damage and wake-up while asleep | needs the same counters | favours the oracle: exact step of WAKE_UP and its reward |
| sapling collection (probability 0.1) | only the rate | favours the oracle slightly: an unbiased sample where a predictor must know the rate |
| which achievements are already unlocked | not in the observation; needs memory of the episode | favours the oracle, probably the largest item: the reward of a first-time achievement is always right (TASK-044: this is where the learned model failed) |
| light level | nearly: smooth, but the time of day is hidden | favours the oracle, small |
| plant growth and plants eaten out of view; blocks changed by an arrow (table or furnace becomes path) | no | favours the oracle, rare |
| remembered cells that changed since they were seen | no; the rule calls them known | favours the oracle: their present content is supplied when they come back into view |
| episode limit of 10,000 steps | by counting | negligible |

**Net direction:** every entry favours the oracle or is about neutral. **GO is an optimistic upper bound; NO-GO is the stronger result.**

### Biases in the other direction

* The rule also discards steps a predictor could partly know: most cells of the view in an exploring move, all inventory effects while a zombie is in view, a visible
  death in lava. A real predictor with a finer gate could keep these.
* **The gate depends on the action.** Moves into unseen terrain never get an imagined gradient, while the other actions of the same state do. The entropy term also acts
  on kept rows only. This can pull the policy towards known ground (README, item iv). The sign of the effect on the score is unknown.
* Fewer kept rows with the same number of optimiser steps means noisier imagined gradients than in E2 at the same nominal ratio (README, item vi).

### Why nothing reaches the policy before an action is chosen

* The policy is called as `arm.step(params, carry, obs)`, in the real rollout, in imagination and in evaluation. `seen`, the four booleans and the weights are not among
  its inputs; the GRU state is advanced from observation and action only.
* The gate is computed after the action is sampled, from `o`, `a` and booleans stored before the real step. It does not read the imagined next state, reward or
  termination, so it cannot select transitions by outcome.
* The booleans stay out of the batch of the real PPO update.
* **What does reach the parameters:** the outcomes of the kept simulator branches, through the imagined advantages. That is the oracle part of this control, and the
  reason for the label `oracle-diag-*`.
* Evaluation uses the unchanged evaluator (`epa_harness.py`) and no gate.

### Check that the default is unchanged

With `im_gate=""` the initial state and the lowered XLA program of the oracle, learned (v1, v2, v3) and hybrid modes equal those of the module before this
change (`tests/epa_dyna_pregate_reference.py`, commit `bd750e9`).

## Smoke runs (timing, memory, plausibility; not a result)

Owner's PC (RTX 3060 Ti), 2026-12-24 00:05-00:13 JST, code `2dc35f2`, seed 7190, role `diag`, protocol `oracle-diag-smoke`, 98,304 env steps (24 updates, 22 with
imagination), 2:1 (`im_envs` 8192, `im_epochs` 2, `im_minibatches` 8, `im_start` 0.1). Files: [smoke_e3/](smoke_e3/).

| | `adj` | `view` |
|---|---|---|
| rule (a) fires | 10.1 % | 11.2 % |
| rule (b) fires | 13.4 % | 26.9 % |
| both | 1.4 % | 2.9 % |
| **kept** | **78.0 %** | **64.7 %** |
| effective ratio (kept imagined : real; nominal 2.0) | 1.56 | 1.29 |
| kept, lowest and highest of the 10 bins | 74.2-82.7 % | 62.3-66.5 % |
| `train_seconds` (compilation included) | 144 | 148 |
| job wall time, seconds | 211 | 223 |
| GPU memory in use before / at the peak, MiB (all processes, desktop included) | 2723 / 4969 | 2540 / 4880 |

* The shares are plausible: rule (a) is the same rule in both runs and fires about equally often, and `view` discards about twice as much by rule (b) as `adj`.
* They describe a policy after at most 100k steps. A trained policy lives longer and goes underground, so the shares of a 1M-step run may differ.
* Scaling `train_seconds` by 244 / 24 updates gives about 25 minutes per 1M-step run on this GPU. This is a rough upper estimate, because the compile time is scaled too.
* The files also hold `reward_pct` and `score_pct`. They are one seed at a tenth of the budget and say nothing about E3.
