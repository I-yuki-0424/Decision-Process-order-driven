# Phase 5, G5.2 screening: can a learned check win back the loss from committing? (pre-registration)

Task: TASK-20261230-052. Written 2026-12-30, before any code or run of this task. After the merge the text above "Amendments" is not edited; later changes are dated amendments.

**Question.** Committing 2 or 4 actions with random acceptance lost 8.91 and 13.48 points of `reward_pct` ([pre-check](../2026-12-28_phase5_prechecks/RESULTS.md)). Can a **learned** check, which decides when to commit, win that back?

**What this is not.** A diagnostic on tuning seeds. No gate run, no gate id, no line set. Background: [PROPOSAL.md](../2026-12-28_phase5_lines/PROPOSAL.md) (not decided).

**"PC" below** is the pre-check specification, [2026-12-28_phase5_prechecks/README.md](../2026-12-28_phase5_prechecks/README.md). Whatever is not stated here is as in PC sections 5 to 9.

**Verdicts (section 9): P0, R2, L2, R4, L4 are all GO. None is STOPPED.**

## 1. Arms

| id | who accepts | extra flags | arm name in the file | `params_total` / `params_deployed` |
|---|---|---|---|---|
| P0 | no commits | none | `gru256+ln+skip+tp1` | 1,254,358 / 879,763 |
| R2 | coin | `--commit-k 2 --commit-check random` | `gru256+ln+skip+tp1+commit2chk_rand` | 1,368,297 / 993,702 |
| L2 | learned check | `--commit-k 2 --commit-check learned` | `gru256+ln+skip+tp1+commit2chk_learned` | 1,368,297 / 993,702 |
| R4 | coin | `--commit-k 4 --commit-check random` | `gru256+ln+skip+tp1+commit4chk_rand` | 1,383,785 / 1,009,190 |
| L4 | learned check | `--commit-k 4 --commit-check learned` | `gru256+ln+skip+tp1+commit4chk_learned` | 1,383,785 / 1,009,190 |

* Recipe: the shared recipe of PC section 1, unchanged for all arms. 244 updates x 4,096 = **999,424** real env steps. P0 runs the unchanged `GRUArm` and `Trainer`.
* Protocol `diag-phase5-g52-screening`, `--phase 5 --role diag`, no `--gate-id`, `--seed-convention mlflow_v11`.
* **R and L are one agent.** They have the same parameters and the same training work. Only the acceptance rule differs (3.3), and two things that follow from it (5.1, 5.2).
* Target share of committed steps: **f = 0.52** in R and L. Acceptance probability p = f / (k - f (k - 1)): **0.351351** (k = 2), **0.213115** (k = 4). The code computes it, it is not typed.

Parameters added to P0:

| part | where | k = 2 | k = 4 |
|---|---|---|---|
| head for actions 2..k (PC 5.2) | `params["pi"]["commit"]` | 70,161 | 74,769 |
| extra input (3.2) | `params["pi"]["told"]` | 8,704 | 17,408 |
| check (4.1) | `params["chk"]` | 35,073 | 37,249 |
| final threshold (4.4) | `params["thr"]` | 1 | 1 |

All of them count as deployed, in R too, although R does not use its check. A run with another count is a defect.

## 2. Seeds and readings

| use | train | evaluation (offset 382) |
|---|---|---|
| runs, 10 per arm, 50 runs | 8100-8109 | 8482-8491 |
| smoke | 8091 | 8473 |

**Seed check, 2026-12-30, at `7fc26f2`: none of these 22 numbers is in use.**

* Names: none of the 5,871 tracked files under `docs/experiments/` and `output/` has one of them in its path.
* Contents: 967 JSON files there were readable. None has one in a field whose name contains `seed`. None of the 209 `--seeds` arguments in readable JSON files (job files) has one.
* Text after a seed word, or as `__s<seed>`, in `docs/`, `scripts/`, `src/`, `tests/`, `logs/`, `output/` and `CLAUDE.md`: no hit.
* **4,292 of the files, 2,405 of them JSON, are Git LFS pointers. For these only the names were checked.**

**Readings, fixed now.** For each k: w = L - R, d = L - P0, paired by seed, `reward_pct`, unrounded. SE = SD / sqrt(10), sample SD (n - 1). `score_pct` is reported beside it and decides nothing. Stored pre-check runs are neither pooled nor paired with these.

| # | question | label | rule |
|---|---|---|---|
| 1 | Does the check help? | HELPS | mean(w) - 2 SE > 0 |
| | | TOO SMALL | mean(w) + 2 SE < 2.0. If HELPS holds too, both are reported |
| | | UNRESOLVED | neither |
| | | also "f not matched" | mean `commit_f` of L is more than 0.02 below that of R. **HELPS then does not count** |
| 2 | Is the 2.0-point margin in reach? | INSIDE | mean(d) - 2 SE > -2.0 |
| | | OUTSIDE | mean(d) + 2 SE < -2.0 |
| | | UNRESOLVED | otherwise |
| 3 | Would a gate be worth running? | NOT JUSTIFIED | mean(d) + 2 SE < -0.58 (the true d that line B1 needs for 80 % power with 20 seeds) |
| | | POSSIBLE | otherwise |
| 4 | Share won back | none, descriptive | mean(w) / mean(P0 - R), and the value per seed |

* Reading 3 is advice to the owner, not a line. INSIDE and NOT JUSTIFIED can both hold; both are then reported.
* If HELPS is struck out by "f not matched", the label is "f not matched", with TOO SMALL added if that holds.
* Reading 4 is "not defined" where P0 - R is not positive.
* R against P0 (mean, SD, SE) is reported without a label.

**Two diagnostics that change no label**

* **(a) Acceptance 0.** After its normal evaluation, every R and L agent is evaluated once more on the same evaluation seed with every proposal rejected. This hints at whether a difference comes from learning or from acting. It is not a clean split.
* **(b) Quality of the check.** On R's evaluation commits, which the check did not select: the rank correlation of predicted and actual harm. For L: the mean actual harm of its accepted commits against R's. The two agents have different heads, so this difference is not due to selection alone.

**Rules on seeds:** PC section 3, "Rules". No seed is added, replaced or dropped after a result is seen. A crash before the evaluation is repeated once on the same seed and recorded.

**What 10 seeds can show,** if the SD is the 2.23 of the pre-check (2 SE = 1.41; the SD of w and d is not measured):

| label | needs |
|---|---|
| HELPS | mean(w) above 1.41 |
| TOO SMALL | mean(w) below 0.59 |
| INSIDE / OUTSIDE | mean(d) above -0.59 / below -3.41 |
| NOT JUSTIFIED | mean(d) below -1.99 |

The five arms share seeds, and L2 and L4 share P0. No correction is made for reading several labels.

## 3. Acting

### 3.1 What stays

Decisions, pending actions, episode ends, random streams of the actions and the env, and the head for actions 2..k are those of PC 5.1 and 5.2. While a commit runs, the policy reads no observation and its state h stays as it was.

### 3.2 Extra input: what was executed

* `told` = the k actions of the previous commit, if that commit was **accepted** and the episode did not end since. Otherwise none. It is made of k one-hot slots of 17; "none" is all zeros (index 17 in the stored integers).
* If `told` is not none, all k actions were executed, because a commit cut by an episode end is followed by "none".
* **Where it enters: at the GRU input only.** `gru_in = LN(x) + told_onehot @ W_told`, then the existing GRU matrix. x is the embedding. `W_told` has shape (17 k, 256), **no bias**, starts at zero, and is in `params["pi"]`.
* Why there: the embedding x stays a function of the observation alone. So the skip path to the heads and the check's input "embedding of the current observation" keep their meaning. The heads get the information through h. Adding it after the LayerNorm keeps "none" exactly neutral.
* Every call that computes a state at a decision uses it, also the bootstrap value after tick 63.
* With acceptance 0, `told` is always zero, the gradient of `W_told` is exactly zero and it stays zero.

### 3.3 Who accepts

At a decision a1..ak are proposed and the check gives the predicted harm g. Each decision is a **coin decision** or a **threshold decision**.

| phase | R | L |
|---|---|---|
| updates 1-12 (49,152 env steps) | coin | coin |
| updates 13-244 | coin | with probability 0.10 a coin decision, otherwise threshold |
| evaluation | coin | threshold, never a coin |
| second evaluation | all rejected | all rejected |

* Coin: accept if `uniform(fold_in(k1, 100)) < p`, as in the pre-check.
* Threshold: accept if g < theta (4.4). Accepted: planned length m = k. Rejected: m = 1.
* Which kind it is, in L: `uniform(fold_in(k1, 101)) < 0.10`. It depends on neither the state nor the proposal. The flag `by_coin` is stored.
* A commit in progress when update 13 starts simply goes on.

### 3.4 Acting work

Counted as in PC 5.6 (matrix products, one-hot inputs counted in full), in R and in L.

| per decision | k = 2 | k = 4 |
|---|---|---|
| P0 and head (PC 5.6) | 942,976 | 965,760 |
| extra input, 17 k x 256 | 8,704 | 17,408 |
| check, (512 + 17 k) x 64 + 64 x 1 | 35,008 | 37,184 |
| **sum** | **986,688** | **1,020,352** |
| relative to P0's 872,960 | 1.1303 | 1.1688 |
| decisions per env step at f = 0.52 | 0.74 | 0.61 |
| **work per env step relative to P0** | **0.836** | **0.713** |
| limit | 0.90 | 0.75 |
| f at which the limit is met | 0.408 | 0.478 |

If the mean `acting_macs_rel` of an arm is above its limit, the report says "over the size limit" next to its labels.

## 4. The check

### 4.1 Network

* Input, read once at the decision, before the first action: `[h_new, x, onehot(a1..ak)]`, 512 + 17 k numbers. No observation from later, no simulator (P3), no game knowledge (P5).
* `g = W2 tanh(W1 input + b1) + b2`, width 64, linear output. `_ortho` init, gain sqrt 2 and 0.01, biases 0, keys `split(fold_in(key, 0x81))`. P0's and the head's parameters keep their init.
* **It sits in its own top-level key `params["chk"]`,** not in `params["pi"]`. `make_optimizer` then gives it its own gradient clip (0.5) and Adam with the same schedule. Inside `pi` it would change every other update through the shared clip.
* Its inputs pass through `stop_gradient`. No gradient of its loss reaches another parameter.

### 4.2 Label: the actual harm of a commit

For an executed accepted commit decided at tick t:

* Shadow state: `s_1` = the new h of the decision. For j = 2..k: `s_j` = GRU step from `s_{j-1}` on the observation really seen at tick t + j - 1, **with `told` = none**, as the agent sees it after rejections.
* `harm = sum over j = 2..k of KL(look_j || head_j)`, natural log, over all 17 actions. `look_j` = P0's actor on `[s_j, embedding of that observation]`. `head_j` = the head's distribution that chose aj at the decision.
* So harm is large where an agent that looks would act differently from the action fixed in advance.
* **Parameters:** those of the rollout, for both distributions. The label is a constant during the 4 epochs.
* The shadow state never reaches the acting policy: the next decision starts from the held h. In the evaluation it is computed only to measure harm, with the final parameters, and is not acting work.
* No extra env step is taken. `env_steps_auxiliary` = 0.

**Which commits get a label.** Only accepted commits with t + k <= T, **of which all k actions were executed**. If the k-th action ends the episode, the commit is complete and has a label. A rejected proposal has none.

*Changed default: commits cut short by an episode end get no label.* The task's sum over the executed steps has fewer terms there, so dying early would look harmless. Without them the check learns the expected harm **given that the agent survives the commit**. **Effect: the check is blind to death.** It neither seeks nor avoids it. The share of cut commits is reported.

### 4.3 Loss

* `L_chk = sum(y (g - harm)^2) / max(sum(y), 1)` over a minibatch, y = 1 for labelled commits. Coefficient 1. Squared error on the plain sum, because the mean harm at a fixed share is what a threshold on the expected harm minimises.
* g is recomputed in the loss pass from the current h and x (`stop_gradient`) and the stored proposal. Same epochs and minibatches as PPO.
* The recorded `grad_norm` covers `pi` only. The transition loss column does not contain `L_chk`.

### 4.4 Threshold (settled point 3)

**Rule, after every update, in R and L:**

1. With the parameters **after** the update, recompute g for all M decisions of the rollout just used, coin or not, included or not. This is one forward scan from the stored h at the rollout start, without gradient.
2. Sort them. With m = round(p M), theta = the midpoint of the m-th and the (m + 1)-th value. This theta is used in the next rollout.

**For the evaluation,** theta = the mean of the thetas after the last max(1, round(0.04 x updates)) updates: 10 of 244 (1 of 24 in the smoke). It is then frozen.

| choice | reason |
|---|---|
| recomputed with the new parameters, also after the last update | a theta from the rollout belongs to older parameters. The final one belongs to the parameters that are evaluated |
| a quantile, no feedback on the measured f | the link p = f / (k - f (k - 1)) is a count: accepted commits run k steps, rejected ones 1. It needs no independence, only that few commits are cut. R uses the same p, so cut commits lower f in both arms alike |
| all decisions, not only threshold decisions | the 10 % are drawn at random, so both have the same distribution, and all give less noise |
| mean of the last 10 | one rollout gives a noisy quantile. The learning rate is then below 5 % of its peak, so the 10 belong to nearly equal parameters |

* **f is held on threshold decisions only.** The coin has its own p, so it holds f on the coin decisions. Their shares are recorded separately.
* R computes theta too and ignores it (equal work).
* **How it reaches the evaluation:** theta is a column of the training curve. The new trainer's `train` calls the existing one, takes the mean, and returns `{"pi", "chk", "thr": {"theta"}}`. The optimiser never sees `thr`. The parameter counts are taken from this returned tree. No evaluation episode enters it.

## 5. Learning

The unit is the decision, with GAE over decisions as in PC 5.4. These rules replace or add to it.

### 5.1 Which actions enter the ratio (settled point 1)

**One rule for R and L: an action enters the joint log-probability if and only if it could influence what happened, by being executed or by being read by a threshold decision.**

| decision | actions counted |
|---|---|
| coin decision, accepted or rejected | the n executed ones |
| threshold decision, accepted or rejected | all k proposed ones |

The entropy term sums over the same actions. In R every decision is a coin decision, so R learns by the rule of the pre-check.

| alternative | why not |
|---|---|
| executed actions only, everywhere | in L the accepted proposals are a selected sample. Their score has a mean other than zero, and the effect of a2..ak on being accepted is lost. That bias would exist in L only |
| all proposed actions, everywhere | right gradient, but on a coin rejection a2..ak have no effect, so it only adds noise. And with acceptance 0 the loss would no longer equal P0's, which the owner requires |

**Remaining bias and side effects**

* The gradient treats the check and theta as a fixed part of the world. But acceptance also depends on the policy's parameters through h and x. That part is ignored.
* L counts more actions per decision than R. Its ratio reaches the clip sooner, its gradient is noisier, and its head gets more entropy bonus. This most likely works **against** L, so it can hide a benefit and is a weak explanation for HELPS. The entropy of the head is recorded for R and L.

### 5.2 Commits that are cut (settled point 2)

| case | PPO loss | label |
|---|---|---|
| episode ends inside the commit | included. R runs to the death, D = 1, no bootstrap. Counted actions as in 5.1 | none |
| commit crosses the end of the rollout | left out in both rollouts. It is carried over and executed; its value still bootstraps the decision before it | none |

**Inclusion rule.** T = 64, decision at tick t.

| decision | included if |
|---|---|
| coin | t + m <= T, m = planned length (PC 5.4, kept) |
| threshold | **t + k <= T, also when rejected** |

* Why the second row: under PC's rule only the rejected decisions would remain in the last k - 1 ticks. With a coin that is harmless. With a check it is a selection by predicted harm, and the gradient of a2..ak would be biased there.
* Cost: L leaves out about 1.5 % (k = 2) and 4.3 % (k = 4) of its decisions, R about 0.5 % and 1.0 %. This works slightly against L.
* The rule applies to every loss term, to the value normalisation and to the advantage normalisation.
* With acceptance 0 by the coin everything is included, as in P0.

### 5.3 Implementation notes that fix the meaning

* One network call per env and tick is enough: input h at a decision, s inside a commit. Its output is used for acting at decisions only.
* A complete commit has fixed length, so its label found at tick t + k - 1 belongs to tick t.
* "Acceptance 0" means a coin with p = 0 for all decisions (constructor argument, tests and second evaluation). A threshold of minus infinity acts the same, but counts all k actions in the loss, so it does not learn like P0.

## 6. Evaluation

* As PC 5.5: 256 fresh envs, first episode, sampled actions, final parameters, achievements after every tick.
* The second evaluation uses the same seed and keys. Its `commit_f` must be 0; otherwise the run is a defect.
* Harm statistics use the accepted, complete commits of first episodes. Rank correlation: Spearman with average ranks, pooled over the commits of one seed, then mean and SE over seeds. L's own value is reported, but it is computed on commits selected by the check and is not compared with R's.

## 7. Tests before the smoke

`tests/test_epa_commit_check.py`. The tests of the pre-check must still pass.

| # | test |
|---|---|
| 1 | acceptance 0 (coin, p = 0), R and L: the first rollout equals P0's bit for bit (actions, rewards, observations). Loss without `L_chk` and gradients of P0's parameters agree to a relative 1e-4. The gradients of `told` and of the head are 0 |
| 2 | another observation inside an accepted commit changes neither the actions of the commit, nor h, nor g, nor the acceptance. It does change the label |
| 3 | `told`: the k actions after an accepted commit; none after a rejection, an episode end, and at the start |
| 4 | labels exist only for accepted, complete commits with t + k <= T; none for rejected, cut and crossing ones. The value equals a plain Python loop with an explicit shadow state |
| 5 | with and without `L_chk`: gradients, clipped updates and new values of all `pi` parameters are identical. The loss of the check has zero gradient on `pi` |
| 6 | the loss recomputes the stored joint log-probability at unchanged parameters (KL 0) in R and L |
| 7 | changing a2..ak of a **coin-rejected** decision leaves the PPO loss unchanged; of a **threshold-rejected** decision it changes it |
| 8 | inclusion by 5.2 for all four cases at the end of a rollout; GAE equals a plain loop |
| 9 | theta: the quantile rule on made-up predictions accepts m of M. In a short real L run, the accepted share of the threshold decisions, turned into f, is within 0.05 of 0.52 after the coin phase |
| 10 | no coin decision in L's evaluation; the coin phase is 12 updates; the final theta is the mean of the last 10 |
| 11 | parameter counts of section 1, multiply-adds of 3.4, shared initial parameters equal in all arms |
| 12 | 244 updates and exactly 999,424 real env steps |
| 13 | the runner: a command without the new flags gives the same trainer, arm name, `arm_key` and config as before; the refusals of section 8 |

An independent review against this file comes before the smoke, as in the pre-check.

## 8. Names

**Code:** `src/pipeline/epa_commit_check.py` (trainer and evaluator; `epa_commit.py`, `epa_harness.py` and `epa_policies.py` unchanged), `scripts/run_epa_mini.py`.

**New flags, all off by default.** Stored pre-check commands keep their meaning.

| flag | default | meaning |
|---|---|---|
| `--commit-check {random,learned}` | empty = off | selects the new trainer; needs `--commit-k` |
| `--commit-f F` | 0.52 when the check is on | target share |
| `--commit-coin-updates N` | 12 when the check is on | length of the coin phase in updates |
| `--commit-coin-share S` | 0.1 when the check is on | later share of coin decisions in L |

* The job files pass all of them explicitly, for R and L.
* Refused: any of the last three without `--commit-check`; `--commit-accept` together with `--commit-check`; everything that `--commit-k` refuses already (role `final`, gate id, Dyna, replay, `--eval-at`, `--rew-small` other than 1, another arm).

**Record**

| what | value |
|---|---|
| `arm_key` | `ppo_gru_commit_chk` (P0: `ppo_gru`) |
| added to `config` | `commit_k`, `commit_accept` (= p), `commit_check`, `commit_f_target`, `commit_coin_updates`, `commit_coin_share` |

No name contains the word that MLflow uses to flag simulator controls.

**Fields per seed.** Null means: does not apply.

| field | definition |
|---|---|
| `commit_f`, `decisions_per_env_step`, `acting_macs_rel` | PC 5.6, in the normal evaluation |
| `train_commit_f`, `train_decisions_left_out` | as in the pre-check, all updates |
| `train_commit_f_post` | share of steps under an accepted commit, updates 13 to the end |
| `train_thr_f` | k q / (k q + 1 - q), q = accepted share of the threshold decisions, updates 13 to the end. Null in R |
| `train_coin_share` | coin decisions / decisions, updates 13 to the end. 1.0 in R, about 0.10 in L |
| `chk_threshold` | the frozen theta (R: computed, unused) |
| `chk_threshold_curve` | theta, 10 bins over training |
| `chk_labels_total` | labelled commits in training |
| `chk_cut_share` | accepted, included commits cut by an episode end / accepted, included commits, in training |
| `chk_loss_curve`, `chk_grad_norm_curve` | 10 bins |
| `head_entropy_curve` | mean entropy per proposed action 2..k over included decisions, 10 bins |
| `eval_harm_rank_corr` | Spearman correlation of g and harm |
| `eval_harm_pred_mean`, `eval_harm_actual_mean` | means over the same commits |
| `eval_harm_commits` | number of these commits |
| `eval_accept0` | object with `reward_pct`, `score_pct`, `achievement_rates_pct`, `eval_mean_length`, `eval_censored`, `commit_f` |

A bin without a label is null in the loss curve.

**Files**

| what | name |
|---|---|
| job files, their writer | `jobs/t052-{smoke,a,b}.json`, `make_jobs.py` (this directory) |
| smoke results | `results/SMOKE/<arm>__s8091.json` |
| results | `results/<arm>__s<seed>.json`, arm = P0, R2, L2, R4, L4; the same files in `output/phase5/g52_t052/` |
| analysis, report | `report.py`, `RESULTS.md` (this directory) |

Before the first ingest: the four new arm names go into `MODEL_REGISTRY.yaml` (`status: provisional`, no `proper_name`) and the new `config` keys into `MLFLOW_PARAM_NAMES.yaml`. Ingest from `output/phase5/g52_t052/` with `--root output`. The smoke is not ingested.

## 9. Critical review

| check | finding |
|---|---|
| leakage, simulator (P3) | none. The check reads what the policy has at the decision. The label uses later observations, for training and measuring only |
| labels (P4), counted steps (P10) | only commits the agent executed inside the 999,424 steps |
| game knowledge (P5) | none |
| seeds (P8) | tuning seeds, unused so far. Theta comes from training rollouts only |
| equal effort (P9) | the recipe was tuned for P0 only. No arm is re-tuned. This works against R and L alike |
| can it fail? | yes. Labels 1 to 3 are in reward, not in the check's own measure, and every label can come out |

**Limits of the harm label**

* **It measures disagreement between two policies of the same agent, not lost reward.** Two policies can differ where nothing is at stake, and agree on a bad action.
* It is small where both are near uniform. So early in training the check may prefer moments where the agent does not know what to do.
* It is blind to death (4.2).
* **L's selection feeds back into its own label.** The head is rewarded for actions 2..k on accepted commits. So it gets better where L already commits, and predicted harm falls there. Without the 10 % coin decisions L would never see the rest again. Only about 2 % (k = 4) and 3.5 % (k = 2) of L's later decisions are commits accepted by that coin, so the check's estimates for normally rejected moments rest on little data.
* A check that predicts harm perfectly could still win back no reward.

**Limits of the comparison**

* w is the effect of the whole difference between R and L: which moments are committed, the data this produces, and the learning rules of 5.1 and 5.2. Diagnostic (a) only hints at the parts.
* The differences in 5.1 and 5.2 mostly work against L. **TOO SMALL and OUTSIDE therefore hold for this learner,** not for every possible check.
* R is not the pre-check arm again: it is told what was executed, has another f, and carries a check.
* Both k are read at f near 0.52 only.

**Verdicts**

| arm | verdict | reason |
|---|---|---|
| P0 | **GO** | unchanged control |
| R2, R4 | **GO** | the coin is independent of the state, and the learning rule is that of the pre-check. They give the loss that a check must win back |
| L2, L4 | **GO** | the selection bias of the ratio and of the rollout end is removed. The rest is stated above and does not make the reading impossible to fail |

**Claims that would not follow**

* From HELPS: "G5.2 passes" or "committing is as good as looking". Only readings 2 and 3 speak about P0.
* From TOO SMALL, UNRESOLVED or OUTSIDE: "no check can help". One label, one size, one f and one budget were tried.
* From a high rank correlation: "the check helps". It shows that disagreement can be predicted.
* From `acting_macs_rel` below 1: "faster". The batched code computes the network at every tick.
* From any value here: a comparison with a gate, a paper value, block Z or the pre-check runs.

## 10. Compute

**Kaggle only**: private kernels, 2 x T4, `scripts/kaggle_predab.py` with its pins, **at most two GPU kernels at once**. **One pushed, clean commit for all 50 runs.** No training on the VPS or the PC.

| kernel | jobs |
|---|---|
| `t052-smoke` | five arms, seed 8091 |
| `t052-a` | seeds 8100-8104, all five arms, 25 runs |
| `t052-b` | seeds 8105-8109, all five arms, 25 runs |

Jobs are ordered by seed, then P0, R2, L2, R4, L4. A kernel cut short leaves complete seeds first.

**Smoke.** The same commands with `--steps 100000` (24 updates, 98,304 executed). The coin phase stays 12 updates, so 12 updates use the threshold. **Its scores decide nothing.** All of these must hold:

| check | pass |
|---|---|
| run | ends with code 0; `validate()` reports nothing missing; values finite, except the SE of one seed |
| env steps, parameters | 98,304; the counts of section 1 |
| labels | `phase` 5, `gate_id` null, `gate_eligible` false, protocol and arm names of section 1 |
| `commit_f`, evaluation | R: within **0.05** of 0.52. L: within **0.10** |
| training f | R: `train_commit_f_post` within 0.03. L: `train_thr_f` within **0.05** |
| `train_coin_share` | R: exactly 1. L: 0.10 +- 0.02 |
| `acting_macs_rel` | R: at most 0.90 (k = 2) and 0.75 (k = 4). L: equals the value computed from its decisions; the limit is not tested here |
| check | `chk_labels_total` at least 1,000; `eval_harm_rank_corr` finite; `eval_harm_actual_mean` above 0 |
| `eval_accept0` | present, its `commit_f` exactly 0 |

* L's limit for f is wider because its theta comes from one rollout of a short training. In the full runs f is not a pass rule: reading 1 handles it.
* After a failure only defects are fixed, by dated amendment, and the smoke is repeated on the same seed. If L misses f without a defect, a new threshold rule needs an amendment before any of the 50 runs.

**Projection** (as PC section 7). Seconds per run of an arm = 421 + 10.17 x max(0, smoke `wall_seconds` of the arm - that of P0). 421 s is P0's measured mean in the pre-check (0.117 GPU-hours). Session hours = 10 x (sum over the five arms) / 2 / 3600 + 0.1 per kernel. It counts extra compile time ten times, so it is on the high side.

* **Above 9 session hours: seeds 8100-8107 for all arms** (`t052-a` 8100-8103, `t052-b` 8104-8107), by amendment before the runs. SE then uses sqrt(8); the readings stay.
* Expected, not measured: if R and L take 1.2 to 2 times P0, 3.6 to 5.5 session hours.
* The quota is read before each push. 13.59 h were left on 2026-12-29 01:07 JST, refresh 2027-01-02 09:00 JST. If the projection exceeds what is left, the kernels wait. No arm is dropped.

## Amendments

### 1 (2026-12-30, after the smoke, before any of the 50 runs)

Source: [SMOKE.md](SMOKE.md).

* **Seeds:** the projection is 4.70 session hours, under the 9 hours of section 10. **All 10 seeds 8100-8109 stay** for all five arms. `report.py` is unchanged.
* **`sec`** of the 1M-step jobs: P0 450, R2 800, L2 750, R4 850, L4 600 (`make_jobs.py`; `jobs/t052-a.json`, `jobs/t052-b.json`).
* **The smoke failed for L4** on one rule of section 10: `train_thr_f` = 0.466, 0.054 below the target 0.52 (limit 0.05). P0, R2, L2 and R4 pass. No code defect is known.
* By section 10, **none of the 50 runs may be pushed** until a further amendment gives a new threshold rule. This amendment does not give one, and no code was changed.

### 2 (2026-12-30, after the diagnosis, before the second smoke and before any of the 50 runs)

Source: [DIAGNOSIS.md](DIAGNOSIS.md). This is the new threshold rule that amendment 1 asks for. It replaces "at p" in step 2 of 4.4. Everything else in 4.4 stays.

**Cause of the miss, measured.** Theta is a quantile over the states the check has just been trained on. There its predictions are lower than on fresh states, so theta is too low for the next rollout.

| pooled over seeds 8091 and 8093, rollouts 13-24 | target | share below the registered theta, as f | share below a theta taken from an independent fresh rollout, as f |
|---|---|---|---|
| L2 | 0.52 | 0.487 | 0.529 |
| L4 | 0.52 | 0.449 | 0.519 |

* The fit to the same data accounts for the whole gap: +0.031 +- 0.011 (k = 2) and +0.050 +- 0.009 (k = 4) in the share of decisions. Old proposals and a drift of the states show no effect. No defect in acceptance or accounting was found.
* **Why the reason in 4.4 for "no feedback" does not cover this.** That reason is about the step from p to f, which is a count and holds. It says nothing about the step before it: that a quantile at p gives the share p in the **next** rollout. This is true only if both samples have the same distribution. They do not.

**New rule, in L and R** (R computes it and ignores it, as before). The quantile is taken at a level a, not at p. p stays the target.

1. After update 1: a = p. (The first rollout had no theta.)
2. After every later update: b = share of **all** decisions of the rollout just used, coin decisions included, whose prediction **at the time of acting** lay below the theta in force in that rollout. Then **a <- clip(a + 0.25 (p - b), p / 2, 2 p)**.
3. theta = the quantile of 4.4 with m = round(a M), over the predictions recomputed with the parameters after the update.

* The feedback runs through the coin phase too: there theta accepts nothing, but b is still defined.
* Constants: gain 0.25, bounds p / 2 and 2 p: 0.175676 to 0.702703 (k = 2), 0.106557 to 0.426230 (k = 4). **They are fixed, and not tuned on any smoke or diagnosis result.** DIAGNOSIS.md section 5 replays this one rule on recorded rollouts; no other value was tried.
* The code also caps a at 1, because a level is a share. For the registered p this never acts.
* **Evaluation unchanged:** the mean of the last 10 thetas (1 in the smoke), frozen. No evaluation episode enters theta or a.
* Code: `LEVEL_GAIN`, `LEVEL_MIN`, `LEVEL_MAX`, `CommitCheckTrainer._next_level`. Tests: `TestLevel` in `tests/test_epa_commit_check.py`. Gain 0 is the old rule; R trains bit for bit the same with gain 0 and 0.25.

**What does not change:** limits, seeds, readings, the target f = 0.52, arms, parameter counts, env steps. **The 0.05 limit for `train_thr_f` is NOT widened.** P0's trainer is not touched.

**New fields per seed** (R and L)

| field | definition |
|---|---|
| `chk_level_curve` | a, 10 bins over training, like `chk_threshold_curve` |
| `chk_level` | a after the last update |

`report.py`: `load()` also skips the directory `results/SMOKE2`, where the second smoke is stored. Nothing else in it changes, so it does not require the new fields.

**Second smoke:** the five arms again on seed 8091 (evaluation 8473), with all rules of section 10 and one more:

| check | pass |
|---|---|
| last level of L (`chk_level`) | strictly inside its bounds: more than 1e-6 (rounding) away from p / 2 and from 2 p |

**It is repeated once. If it fails, there is no third smoke, no further threshold rule and none of the 50 runs.** This replaces the last bullet under the smoke table in section 10.

**Limits**

* With feedback on the training share, the rule for `train_thr_f` mostly tests that the feedback works. It is weak evidence that theta carries over to new episodes.
* **The evaluation f is never fed back, so it is the independent evidence.** Evaluation `commit_f` of L minus that of R, for each k, is reported beside the smoke table, **without a pass rule**. Below -0.02 it is a warning that reading 1 may end as "f not matched".
* The rule corrects the mean share, not the scatter between rollouts. The replay is open loop, an indication and not a test; L4 on seed 8093 was still 0.026 low in it.

### 3 (2026-12-30, after the second smoke, before any of the 50 runs)

Source: [SMOKE2.md](SMOKE2.md).

* **The second smoke passed:** all five arms meet every rule of section 10 and the added rule of amendment 2 (commit `07763bde`, seed 8091). The 50 runs may be pushed.
* **Seeds:** the projection is 4.94 session hours, under 9. **All 10 seeds 8100-8109 stay** for all five arms. `report.py` is unchanged.
* **`sec`** of the 1M-step jobs: P0 450, R2 800, L2 800, R4 900, L4 600 (`make_jobs.py`; `jobs/t052-a.json`, `jobs/t052-b.json`). This replaces the values of amendment 1.
* **Warning, no pass rule:** evaluation `commit_f` of L2 minus R2 is -0.081 (below -0.02), so reading 1 for k = 2 may end as "f not matched". For k = 4 it is -0.014.
