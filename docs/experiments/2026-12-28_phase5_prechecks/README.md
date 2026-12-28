# Phase 5 pre-checks C1 and C2 (pre-registration, written before any run)

Task: TASK-20261228-051. Written 2026-12-28, before any code or run of this task. After the merge the text above "Amendments" is not edited; later changes are dated amendments.

**Questions**

* **C1** (upper bound for G5.1): if the agent is told the simulator's true success of every action, does it score higher than the same agent without it?
* **C2** (for G5.2): how much reward is lost when the agent commits 2 or 4 actions and a random check accepts them?

**What this is not.** Two diagnostics on tuning seeds. No gate run, no gate id. No line of G5.1 or G5.2 is set here; the owner sets them. Background: [PROPOSAL.md](../2026-12-28_phase5_lines/PROPOSAL.md) (not decided).

Metrics are `reward_pct` / `score_pct` as defined in `../../core/MASTER_GUIDANCE.xml`.

## 1. Arms

| id | `--arm` | extra `arm_kwargs` | arm name in the file | protocol | `params_total` / `params_deployed` |
|---|---|---|---|---|---|
| P0 | `ppo_gru` | none | `gru256+ln+skip+tp1` | `diag-phase5-precheck` | 1,254,358 / 879,763 |
| P1 | `ppo_gru_oracle_succ` | none | `gru256+ln+skip+tp1+oracle_succ` | `oracle-diag-phase5-precheck` | 1,254,375 / 879,780 |
| P2 | `ppo_gru_commit` | `commit_k: 2` | `gru256+ln+skip+tp1+commit2rand` | `diag-phase5-precheck` | 1,324,519 / 949,924 |
| P4 | `ppo_gru_commit` | `commit_k: 4` | `gru256+ln+skip+tp1+commit4rand` | `diag-phase5-precheck` | 1,329,127 / 954,532 |

P0 is the one control for both checks. A run with another parameter count is a defect.

**Shared recipe**, that of block Z arm Z2 (job `Z2__s192` in [t048-z-a.json](../2026-12-26_phase1_final/jobs/t048-z-a.json)). Every arm passes every value explicitly:

| setting | value |
|---|---|
| `arm_kwargs` | `{"ln": true, "skip": true, "tp_coef": 1.0}` plus the extra one above |
| envs x env steps per rollout | 64 x 64 |
| epochs x minibatches | 4 x 8 (a minibatch is 8 whole envs) |
| learning rate, warm-up | 1e-3, linear to 0; 0.05 |
| gamma, lambda, clip | 0.97, 0.625, 0.2 |
| entropy, value coefficient, gradient clip | 0.01, 1.0, 0.5 |
| value normalisation, advantage normalisation | 0.99, `batch` |
| off | `ent_final` -1, `rew_small` 1 (no `rs0`), no `remat`, no Dyna, no replay, no `--eval-at` |
| `--steps` | 1000000 = 244 updates x 4096 = **999,424** real env steps |
| evaluation | sampled policy, first episode of 256 fresh envs, final parameters |
| labels | `--phase 5 --role diag`, protocol as above, no `--gate-id`, `--seed-convention mlflow_v11` |

P0 runs the existing `GRUArm` and `Trainer` with no changed line. Environment: Craftax-Classic symbolic 1345-d, default episode length, reward unchanged.

## 2. Seeds

| use | train | evaluation (offset 382) |
|---|---|---|
| runs | 8000-8009 | 8382-8391 |
| smoke | 8090 | 8472 |

10 seeds per arm, the same for all arms, 40 runs.

**Seed check, 2026-12-28, at `a107795`.** None of these 22 numbers is in use.

* Names: none of the 5,726 tracked files under `docs/experiments/` and `output/` has one of them in its path.
* Contents: 918 JSON files were readable. None has one of them in a field whose name contains `seed`.
* **4,252 of the files, 2,516 of them JSON, are Git LFS pointers. For these only the names were checked.**
* A text search for a seed word followed by one of the numbers in `docs/`, `scripts/`, `src/`, `tests/`, `logs/` and the readable part of `output/` gave one hit, `"steps": 8000`, which is not a seed.

## 3. Readings, fixed now

d = arm minus P0, paired by seed, `reward_pct`. SE = SD(d) / sqrt(10), with the sample SD (n - 1). Values are compared unrounded. `score_pct` is reported beside it and decides nothing.

**C1 (arm P1)**

| label | rule |
|---|---|
| HELPS | mean(d) - 2 SE > 0 |
| NO HELP | mean(d) + 2 SE < 1.09 (the effect line A1 can detect) |
| UNRESOLVED | otherwise |

* **If HELPS and NO HELP both hold, the label is HELPS**, always followed by "but smaller than the 1.09 that line A1 can detect". The effect is then positive, but too small for A1 as proposed.
* HELPS is necessary for G5.1 and does not show that a learned predictor helps.

**C2 (arms P2 and P4, each k read separately)**

| label | rule |
|---|---|
| INSIDE the 2.0-point margin of B3 | mean(d) - 2 SE > -2.0 |
| OUTSIDE | mean(d) + 2 SE < -2.0 |
| UNRESOLVED | otherwise |
| also NO ROOM FOR A CHECK | the loss, -mean(d), plus 2 SE is below 1.09, assuming that the best check only recovers the loss |

* INSIDE and OUTSIDE cannot both hold. NO ROOM FOR A CHECK is an addition; when it holds, INSIDE holds too, and both are reported.

**Rules**

* No seed is added, replaced or dropped after a result is seen. All runs are started, whatever the first ones show.
* A crash before the evaluation is repeated once on the same seed and recorded (`mlflow_ingest.py --record-failure`). After a second crash the seed is missing: d is read on the remaining pairs, SE uses their number, and the label carries "n = ...".
* A run that a kernel skipped for time was never started. It is run later on the same seed.
* A finished bad run is a result and is not repeated.

**What 10 seeds can show** (SD of d = 1.72 assumed as in PROPOSAL.md, so 2 SE = 1.09; the SD for these arms is not measured):

| label | needs mean(d) |
|---|---|
| HELPS | above +1.09 |
| NO HELP | below 0.00 |
| INSIDE | above -0.91 |
| OUTSIDE | below -3.09 |
| NO ROOM FOR A CHECK | above 0.00 |

* So a true gain between 0 and 1 point will mostly end UNRESOLVED, and NO ROOM FOR A CHECK is hard to reach. With a larger SD it gets harder still. UNRESOLVED is not "no effect".
* The three comparisons share P0, so a lucky or unlucky P0 moves all three. No correction is made for reading several labels.

## 4. P1: true success of every action

### 4.1 Branches

`env.step` of the auto-reset env does `key_step, key_reset = split(key)`, then `step_env(key_step, state, action, params)`. In the rollout and in the evaluation, `key -> k1, k2 = split(k)`; `k1` samples the action, and env i steps with `split(k2, N)[i]`.

Before the action is sampled, for each env i:

1. `key_step_i = split(split(k2, N)[i])[0]`, the key the real step will use.
2. For each action a = 0..16: `step_env(key_step_i, state_i, a, params)` on the current state, one step, no reset. The state is an immutable array tree, so the real state is untouched.
3. `success[i, a]` from the state before and the state after (4.2).

Every branch, also the one of the action then executed, has the randomness of the real step. The real step is the normal `env_step`. The splits of `k`, `k1` and `k2` stay as in P0.

### 4.2 Success label

The generic label of PROPOSAL.md, read from the simulator state. The hand-written table (`EVENTS`, `succeeded` in `src/pipeline/predictor_scoring.py`) is not used.

`success = 1` if at least one holds, else 0:

* one of the 12 `inventory` counts is higher after than before;
* one of `player_health`, `player_food`, `player_drink`, `player_energy` is higher after than before;
* the class of the cell in front changed.

**Cell in front:** `c = player_position + DIRECTIONS[player_direction]`, both from the state **before** the step. Compared are `map_before[c]` and `map_after[c]`: the same absolute cell, block classes of `state.map` only. Mobs are not part of the class. If c lies outside the 64 x 64 map, this condition is false. For the 11 non-move actions that can be adjusted the player does not move or turn, so this is also the cell in front after the step.

| case | rule |
|---|---|
| the branch ends the episode | the label is computed in the same way from the terminal state, which `step_env` returns without a reset. The agent is **not** told that the branch ends the episode |
| asleep before the step | the env replaces every action by no-op, so all 17 branches are equal. The adjustment is 0 for all actions |
| natural recovery of health | counts as a success of every action in that step (weak spot, kept) |
| a plant in front ripens | the same |
| a hit that does not kill; killing a zombie or skeleton; drinking or eating at a full count | failure, unless something else rose (weak spot, kept) |
| a count at its cap of 9 | that count cannot rise; the cell in front can still show the success |

### 4.3 Adjustment

`logits = actor_logits + awake x mask[a] x B x tanh(g x s[a]) x (2 x success[a] - 1)`

* **B = 3, g = 4**, both fixed. `s` is a learned vector of 17 numbers, starting at 0, stored as `params["pi"]["succ_scale"]`, in the same optimiser group and gradient clip as the policy.
* `mask` is 0 for no-op (0), the 4 moves (1-4) and sleep (6), and 1 for the other 11 actions (5, 7-16). `awake` is 1 - `is_sleeping` before the step.
* **All 17 actions are branched, but only 11 are adjusted.** The task speaks of the success of all 17 actions, PROPOSAL.md gives moves, sleep and no-op no adjustment. The proposal is followed, because the label has no meaning for them. Their success rates are recorded; the one of no-op measures how often the label is true by nature.
* No hard mask. At most, the score gap between a success and a failure is 6, a factor of e^6 = 403 in the odds.
* The same logits are used for sampling, `logp`, the PPO ratio and the entropy.
* **The bits `success` (17) and `awake` are stored in the rollout and reused in the PPO loss.** Nothing is branched again in the loss.
* The critic, the GRU state and the transition-prediction head do not see the bits. The bootstrap value needs no branch.

### 4.4 Can the scale grow early enough?

* Adam moves a parameter by at most about the learning rate per optimiser step. There are 7,808 steps, and the learning rates sum to 3.71 (warm-up 390 steps, then linear to 0).
* If every gradient has the same sign, `tanh` reaches 0.5 after 332 optimiser steps, about **42,000 env steps**, with g = 4. With g = 1 it would take 780 steps, about 100,000 env steps. **This is why g = 4 was added to the proposed formula:** the control should not fail because one number moves slowly.
* Real gradients are noisy, so growth is slower. Rare actions such as `make_iron_pickaxe` may never move their scale.
* Recorded: the 17 final values of `s` and of `B x tanh(g x s)`, and the second one in 10 bins over training.
* **Weak-control flag, fixed now:** if `|tanh(g x s[5])|` (action `do`) is below 0.5 in the bin that ends nearest 500,000 env steps, in more than half of the seeds, the report adds "weak control: the signal was not used" to the C1 label. The label itself does not change.

### 4.5 Bookkeeping

* **P1 breaks P3 on purpose**, in training and in evaluation: oracle upper-bound control, never gate evidence. `gate_eligible` is false. The arm name contains `oracle`, from which `mlflow_ingest.py` sets the tag `oracle_control`. The runner refuses this arm unless the protocol contains `oracle` and the role is `diag`.
* `env_steps_total` = 999,424. `env_steps_auxiliary` = 17 x 999,424 = **16,990,208** branched training steps (smoke: 1,671,168).
* Evaluation branches are counted separately in the per-seed row: `eval_branch_steps` = 17 x 256 x env ticks run by the evaluator, including ticks after an env's first episode.
* **In-run check:** for real steps that did not end the episode, the label of the executed branch must equal the label computed from the real next state. The share is stored as `branch_match` and must be exactly 1.0; otherwise the run is a defect.

## 5. P2 and P4: commits with random acceptance

### 5.1 Acting

Each env has, besides the GRU state h: `pending` (k actions), `pos` and `left` (committed actions still to run). At the start of an episode `left = 0`. At every env tick:

1. **If `left` = 0, decide.** From (h, observation) the network gives the first-action logits (P0's actor), the value, the new h, and the features `hh` = [new h, embedding] (512). Actions a1..ak are proposed (5.2). Then a coin with **p = 1 / (k + 1)** is thrown. Accepted: m = k. Rejected: m = 1. Set `left = m`.
2. Execute the next pending action in the env, `left -= 1`.
3. If the episode ended: `left = 0`, h = 0. The rest of the commit is dropped.

* While `left` > 0 at the start of a tick, h does not change and the new observation is not read by the policy.
* The coin does not depend on the state or the proposal. The rule is the same in training and evaluation.
* **The env is stepped one tick at a time**, so rewards, ends of episodes and achievements are seen at every tick.
* The batched code may compute the network for all envs at every tick. Results at non-decision ticks are discarded.

If no episode ends inside a commit: f = p k / (p k + 1 - p) = **0.5**, and decisions per env step = (k + 1) / (2k) = **0.75** (k = 2) and **0.625** (k = 4).

**Random streams.** `k` and `k1, k2 = split(k)` as in P0. a1 uses `k1`, aj uses `fold_in(k1, j)` for j = 2..k, the coin uses `fold_in(k1, 100)`, the env uses `k2`.

### 5.2 Head for actions 2..k

One small network, shared by j = 2..k, autoregressive on the earlier proposed actions:

* `u_j` (18 (k - 1) numbers) = the one-hot vectors of a1..a(k-1) in fixed slots of 17, with slots j and later set to 0, then a one-hot of j - 1 with length k - 1.
* `z_j = tanh(W_h hh + W_a u_j + b)`, width 128; `logits_j = W_o z_j + b_o`. No LayerNorm.
* Init: [W_h; W_a] is one orthogonal matrix (gain sqrt 2), W_o orthogonal (gain 0.01), biases 0, i.e. `_ortho`. Parameters in `params["pi"]["commit"]` = `{"h", "o"}`, keys = `split(fold_in(key, 0x80))`. P0's parameters keep their init.
* Size: 70,161 (k = 2) and 74,769 (k = 4) parameters.
* It is trained by the PPO loss only, in the same optimiser group and gradient clip.

### 5.3 The recurrent state does not see the executed actions

**Not fed in.** GRU-TP does not read past actions, and at acceptance 0 the arm must equal P0. **Departure from PROPOSAL.md**, whose agent updates the state from the observation and the executed actions.

What this means for the reading: at the next decision the agent does not know whether the last proposal was accepted or how many ticks passed, except as far as the observation shows it. The measured loss includes this. An agent that is told may lose less. So OUTSIDE holds for this agent only.

### 5.4 Learning: the unit is the decision

T = 64 ticks, numbered 0..63. A decision at tick t with planned length m (k or 1):

* **Included** in all losses if and only if **t + m <= T**. This uses the planned length, also if the episode ends earlier.
* Executed length n = m, or less if the episode ended at an earlier tick of the commit.
* `R = sum_{i=0}^{n-1} gamma^i r_{t+i}`. `D` = 1 if the episode ended at tick t + n - 1.

**Rollout boundary.** The rollout stays 64 ticks per env, so real env steps are exactly 999,424. A commit that crosses the boundary carries over: `pending`, `pos`, `left` and h are part of the trainer state. Its decision is left out of the loss in both rollouts. Its ticks after the boundary belong to no decision; their rewards are not used. Its value still bootstraps the decision before it.

*Changed default:* the task proposed to leave out the "unfinished" decision. A commit cut short by a death before the boundary is finished, so that rule would keep deaths and drop survivors at the end of a rollout. With the planned length, whether a decision at tick t is included depends only on the coin.

Expected share left out: 0.25 / 48 = 0.5 % of the decisions for k = 2, 0.375 / 40 = 0.9 % for k = 4.

**GAE over decisions.** Let t' = t + n be the tick of the next decision in that env.

`A = R + (1 - D) gamma^n V' - V + (1 - D) gamma^n lambda A'`

| next decision | V' | A' |
|---|---|---|
| in the rollout and included | its value | its advantage |
| in the rollout, not included | its value | 0 |
| t' = T | value from the carried h and the observation after tick 63 | 0 |

lambda is applied once per decision, not per tick. The return target is A + V.

**Loss.** Every mean is over included decisions only: sum(w x) / max(sum(w), 1) with w = included.

| term | definition |
|---|---|
| joint log-probability | sum over the **executed** actions, j = 1..n. A rejected proposal gives no signal for actions 2..k, and actions dropped by the end of an episode give none |
| ratio, clip, KL, clip share | from the joint log-probability; clip 0.2 as in P0 |
| entropy | sum over j = 1..n of the entropy of the j-th action distribution given the stored earlier actions; coefficient 0.01 |
| value loss | as P0, clipped |
| value normalisation | running mean and square over the return targets of included decisions |
| advantage normalisation | mean and SD (divisor = count) over included decisions of the whole batch |
| transition prediction | weight 1, the existing formula: features `hh` of the decision, its **first** action, the observation after tick t minus the one at t, and the reward of tick t. Dropped if the episode ended at tick t: its weight is w x (1 - done) and its mean is over that weight |

* For an accepted commit the observation after tick t is a **training target only**. It never reaches the policy while the commit runs.
* **Loss forward pass:** a scan over the 64 ticks from the stored h at the start of the rollout. h is replaced at decision ticks only, held at the others, and set to 0 after a tick that ended the episode. The logits of actions 2..k use the stored proposals as inputs.

### 5.5 Evaluation

* Same evaluator rules as P0: 256 fresh envs, first episode, sampled actions, coin on, key handling as in `evaluate_first_episodes`. `pending`, `pos` and `left` are carried across the 250-tick chunks.
* `masked_achievements()` is applied **after every env tick**. So achievements unlocked at any step of a commit are counted, also in the last commit of an episode. `src/pipeline/epa_chunkppo.py` looks only after a whole commit and misses them; it is not used.
* **One exception, the same for all four arms:** an achievement unlocked on the very tick that ends the episode is not visible, because the env has already reset. This is the documented limit of `masked_achievements()`, and it holds for P0 too. It is kept so that all arms have one metric. The task asked to count the terminal step of a commit; this is done except where that tick also ends the episode.

### 5.6 Commit statistics

Measured in the evaluation, on ticks of the first episodes only, as a ratio of sums over the 256 episodes of a seed:

| field | definition |
|---|---|
| `commit_f` | ticks executed under an accepted commit (its first action included) / all ticks |
| `decisions_per_env_step` | decisions, accepted or not / all ticks |
| `acting_macs_rel` | decisions x multiply-adds per decision / (ticks x 872,960) |

**Multiply-adds** are those of the matrix products only (no bias, LayerNorm, activation or gate arithmetic), critic and transition-prediction head excluded, rejected proposals included. `W_h hh` is counted once per decision.

| part | multiply-adds |
|---|---|
| P0 per decision: 1345x256 + 256x768 + 256x768 + 512x256 + 256x17 | 872,960 |
| head, k = 2: 512x128 + 1 x (18x128 + 128x17) | 70,016 |
| head, k = 4: 512x128 + 3 x (54x128 + 128x17) | 92,800 |

Expected if no episode ends inside a commit: 1.0802 x 0.75 = **0.810** (k = 2), 1.1063 x 0.625 = **0.691** (k = 4). A learned check would come on top; none exists here.

## 6. Tests before the smoke

| arm | test |
|---|---|
| P1 | with `s` = 0 the first rollout equals P0's bit for bit (actions, rewards, observations); the executed branch equals the real next state when the episode goes on; adjustment 0 for the 6 masked actions and while asleep; the loss recomputes the stored `logp` at unchanged parameters |
| P2, P4 | with p forced to 0 (`commit_accept: 0`, tests only) the first rollout equals P0's bit for bit, and loss and gradients of P0's parameters on one batch agree with P0's to a relative 1e-4; masked means may round differently, so later updates need not be identical |
| P2, P4 | the loss recomputes the stored joint `logp` at unchanged parameters; GAE equals a plain Python loop on a hand-made case with a death inside a commit and a commit across the boundary; an accepted commit does not react to a changed observation |
| P2, P4 | an achievement unlocked at step 2 of a commit whose step 3 ends the episode is counted |
| all | parameter counts of section 1; P0's shared parameters have the same init in every arm |

## 7. Compute

**Kaggle only**: 2 x T4, private kernels, `scripts/kaggle_predab.py` with its pins, **at most two GPU kernels at once**. **One pushed, clean commit for all 40 runs.** No training on the VPS or the PC.

| kernel | jobs |
|---|---|
| `t051-smoke` | 4 smokes |
| `t051-a` | seeds 8000-8004, all four arms, 20 runs |
| `t051-b` | seeds 8005-8009, all four arms, 20 runs |

* Jobs are ordered by seed, then P0, P1, P2, P4, so a kernel cut short leaves complete seeds first.
* **Quota**, read 2026-12-28 18:51 JST: 16.62 h left, refresh 2027-01-02 09:00 JST. It is read again before each push.
* **Expected, not measured:** a Z2 run takes 425 s of wall time (mean of block Z). If P1, P2 and P4 take 1 to 2 times that, the 40 runs need 2.4 to 4.1 session hours, plus set-up.

**Smoke.** Each arm with `--steps 100000` (98,304 executed) on seed 8090, otherwise the same command. **Its scores decide nothing.** Pass: the run ends, values are finite, `validate()` accepts the file, env steps are 98,304, the counts of section 1 hold, `branch_match` = 1.0 (P1), and `commit_f` is within 0.05 of 0.5 (P2, P4). After a failure only defects are fixed, by dated amendment.

**Projection.** Seconds per run of an arm = 425 + 10.17 x max(0, smoke `wall_seconds` of the arm - that of P0). Session hours = sum over the runs / 2 / 3600 + 0.1 per kernel. It counts extra compile time ten times, so it is on the high side.

* **More than 12 session hours: seeds 8000-8007 for all arms**, by amendment before the runs. SE then uses sqrt(8); the readings stay.
* If the projection exceeds the quota left, the kernels wait for the refresh. No arm is dropped.

## 8. Critical review

| check | finding |
|---|---|
| leakage, oracle (P3, P4) | **P1 leaks by design**, at decision time, in training and evaluation. Labelled so, never counted. P2 and P4: none; the policy sees its own observations only |
| **P1 knows the luck of the draw** | the branch uses the real step's random key. The agent is told whether *this* try at a sapling (chance 0.1) will work, which no predictor can know. HELPS may partly come from this. Success rate and use of `do` are reported, but the two sources are not separated |
| game knowledge (P5) | the label is generic, but its admissibility is an open owner ruling, and the choice of the 11 adjusted actions is made by hand. Fine in a diagnostic, not settled for a gate |
| seeds (P8), counted steps (P10) | tuning seeds, disjoint from all evaluation blocks and from the ranges proposed for G5.1 and G5.2. Branches are counted as auxiliary steps |
| equal effort (P9) | the recipe was tuned for P0 only. No arm is re-tuned. This works against P1, P2 and P4 |
| can the tests fail? | Yes, every label can come out. But UNRESOLVED is likely for small effects (section 3) |

**Verdict per arm: none is STOPPED.** Each can answer its question with these limits:

* **P1 is an upper bound only for this way of using success** (a bounded shift of the scores). The actor does not read the bits, so it cannot combine them freely. NO HELP does not show that success information is useless, and it is no proof that no predictor could do better by chance.
* **P2 and P4 measure the loss of this whole agent**, not of open-loop acting alone. The loss also contains: fewer decisions to learn from (75 % and 62.5 % of P0's), a new small head trained from about half of the steps or fewer, a joint ratio that reaches the clip sooner, and the missing executed actions (5.3).
* The loss holds at f = 0.5 with random acceptance. It says nothing about a larger share.

**Claims that would not follow**

* From HELPS: "a learned precondition model helps", or "G5.1 will pass".
* From NO HELP: "preconditions do not matter in Craftax". It covers this recipe, this label and this budget.
* From INSIDE: "G5.2 passes", or "verification works". No check was tested.
* From NO ROOM FOR A CHECK: "no check can help". It assumes that the best check only recovers the loss; a check that also changes learning could do more.
* From `acting_macs_rel` below 1: "faster". The batched code computes the network at every tick.
* From any value here: a comparison with a gate, a paper value or block Z. The seeds and the role differ.

## 9. Files and fields

| what | name |
|---|---|
| arms `ppo_gru_oracle_succ`, `ppo_gru_commit` | `src/model/epa_policies.py` (subclasses of `GRUArm`, added to `ARM_BUILDERS`; `GRUArm` unchanged) |
| P1 trainer and evaluator | `src/pipeline/epa_oracle_success.py` |
| P2 / P4 trainer and evaluator | `src/pipeline/epa_commit.py` |
| runner | `scripts/run_epa_mini.py` picks the trainer from the arm; it refuses both new arms with `--role final`, a gate id, Dyna, replay or `--eval-at` |
| tests | `tests/test_epa_oracle_success.py`, `tests/test_epa_commit.py` |
| job files, their writer | `jobs/t051-{smoke,a,b}.json`, `make_jobs.py` (this directory) |
| results | `results/SMOKE/P<0,1,2,4>__s8090.json`, `results/C/P<0,1,2,4>__s<8000-8009>.json` |
| analysis, report | `analyse.py`, `RESULTS.md` (this directory) |

* `src/pipeline/epa_harness.py` and the evaluator file are not changed. The new evaluators are in new modules, so `evaluator_commit` does not cover them; `git_commit` and `code_sha256` do.
* The files follow [RESULT_SCHEMA.md](../RESULT_SCHEMA.md), one seed per file. Extra fields in the `per_seed` row:
  * P1: `succ_scale_final`, `succ_adjust_final` (17 values each), `succ_adjust_curve` (10 bins x 17), `succ_rate` (17, share of successful branches over the training rollouts), `branch_match`, `eval_branch_steps`.
  * P2, P4: `commit_f`, `decisions_per_env_step`, `acting_macs_rel`, `train_commit_f`, `train_decisions_left_out` (share).
* Reported for every arm next to the scores: parameter counts, `train_seconds`, env steps per second (999,424 / `train_seconds`), entropy, approximate KL and clip share.
* Before the first ingest: register the three new arm names in `MODEL_REGISTRY.yaml` (`status: provisional`, no `proper_name`) and `commit_k`, `commit_accept` in `MLFLOW_PARAM_NAMES.yaml`. Ingest from `output/phase5/precheck_t051/` with `--root output`. `mlflow_report.py top` and `ach` would pool P0 with Phase 1 (TASK-050) and are not quoted.

## Amendments

* **2026-12-28, before any run (runner wiring).** Sections 1 and 9 name `ppo_gru_oracle_succ` and `ppo_gru_commit` as `--arm` values in `ARM_BUILDERS`. The runner instead takes `--arm ppo_gru` with `--oracle-success` or `--commit-k K` (acceptance default 1/(K+1)); `epa_policies.py` is unchanged. The two names are the `arm_key` of the record and of the saved parameters. `eval_saved_params.py` cannot rebuild them and stops. Arm names, parameter counts and settings are as registered. P1 may also run with role `tune`.
* **2026-12-28, after the smoke ([SMOKE.md](SMOKE.md)), before any of the 40 runs.** The projection is 3.65 session hours, under the 12-hour line, so **all 10 seeds 8000-8009 stay**. `sec` in `jobs/t051-{a,b}.json` is P0 450, P1 1050, P2 650, P4 450 (only `sec` changed; the smoke job file is as run). The smoke files hold `NaN` in `reward_pct_se` and `score_pct_se`: the SE of one seed is undefined, so this does not fail "values are finite".
