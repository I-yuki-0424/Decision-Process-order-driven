# Predictor A/B and oracle limits, E1-E5 (pre-registration, written before any result)

Task: TASK-20261223-046. It follows `../2026-12-22_reward_memory/` (TASK-044: the one-step model does not learn when an action succeeds) and
`../2026-12-22_phase1_recovery/REDESIGN_PROPOSAL.md` (TASK-045). **No gate run, and no gate is claimed.** Every run is tuning or diagnostic.
This file is committed before any result exists. Later changes are dated amendments at the end; the text above them is not edited.

Metrics are `reward_pct` / `score_pct`. "Ratio" = imagined : real transitions after imagination has started.

## Questions

1. Which predictor handles the deterministic effects of actions on what is in view: trees or a neural model? (E1)
2. Can a generative world model be dropped, i.e. is one imagined step enough if everything hard to predict is discarded? (E2, E3)
3. How accurate must the predictor be? (E4) Where does the v2 observation model lose its gain? (E5, optional)

## Common rules

* **No training on the VPS.** Two lanes, by owner instruction of 2026-12-23:
  * **E1 completely on the owner's PC** through `scripts/pc/dpod_pc.sh`: one GPU job at a time, at most 12 CPU threads, **not before 2026-12-24 00:00 JST**.
  * **E2-E5 completely on one lane, controls included:** Kaggle (private kernels, T4) if its smoke run passes, otherwise the PC. The smoke run
    passes if a private kernel finishes on a T4 with the pinned versions recorded, finite metrics and a result file that `validate()` accepts.
    The lane is chosen once, before the first E2 run, and recorded here as an amendment.
  * **Numbers of different lanes are never paired.** On the state of the Kaggle lane see `../2026-12-22_phase1_recovery/KAGGLE_COMPUTE.md`.
* **Same pins on both lanes:** craftax 1.7.0, jax 0.12.1, flax 0.12.12, optax 0.2.9.
* **999,424 env steps** per run (244 updates x 4096). Craftax-Classic symbolic 1345-d, default episode length, environment reward unchanged,
  sampled policy, 256 fresh evaluation episodes per seed, final parameters only.
* **GRU-TP** = arm `ppo_gru`, kwargs `{"ln": true, "skip": true, "tp_coef": 1.0}`, recipe of `C0` in
  `../2026-11-25_dyna_g12/results/S1` (64 envs x 64 steps, 4 epochs x 8 minibatches, lr 1e-3).
* **Seeds:** E1 7400-7401; E2-E5 7400-7403 (E5 and the reductions below: 7400-7401). Never 192-201 or 574-583. No choice of a best seed or best
  checkpoint; every seed is listed. A crashed run is recorded as a failure and repeated with the same seed and configuration, never with another seed.
* **Oracle arms:** protocol `oracle-diag-*`, role `diag`, `gate_eligible` false, `gate_id` null. The controls C0 of E2: `EP-A-tuning`, role
  `tune`, `gate_id` null. Simulator steps used in imagination are not in the 999,424; they are reported separately (P10).
* **Learned predictors train on executed transitions only (P4). No hand-written game rules in a predictor (P5).**
* Result files: schema v2 with provenance (`../RESULT_SCHEMA.md`).
* Means are compared with decision lines unrounded.

### Following up trends

The owner allowed handling observed trends as appropriate. A follow-up needs a dated amendment here **before its result exists**. It may not move a
decision line, change seeds or replace a registered arm, and it is reported as **exploratory**.

## E1: predictor A/B (offline)

One GRU-TP run per seed writes its transition log. All arms read the same log of that seed. Scoring is **prequential**: a transition is scored only by a
model that has not trained on it. No arm influences the policy.

| arm | model | training |
|---|---|---|
| W0 | v3 one-step model as in TASK-044 (`wm_version` 3, `wm_mem` 64) | 16 steps x 1024 per 4096 transitions = 4 samples per transition; buffer 32,768 |
| W1 | same model | 128 steps x 1024 = 32 samples per transition; buffer 128k (32 rollouts) |
| W2 | small tokenised block-causal model, `REDESIGN_PROPOSAL.md` section 3 | as W1 |
| X0 | XGBoost `hist` on the raw 1345-d observation + one-hot action | refits, see below |
| X1 | X0 + generic relational features. **P5-pending: owner ruling needed** | as X0 |

* **W2 timing gate:** first time 200 model steps on the PC GPU. Above 0.4 s per step W2 is not run; the timing is recorded and W2 is reported as "not run",
  not as failed.
* **X1 features**, all from the agent's own observations and actions: (1) the cell in front, located by the direction bits (17 block classes + 4 mob
  flags); (2) the number of cells in view per class and per mob flag; (3) a latch-style episode memory: for each of the 16 inventory and
  intrinsics slots "has increased" and "has decreased", and for each action "was once followed by an inventory change". The latches use only
  transitions before the current one and are cleared at episode end. No achievement is named. The label "P5-pending: owner ruling needed"
  appears wherever X1 is reported.
* **Targets:** reward, inventory delta, intrinsics delta, block class of the cell in front after the action (front = the direction in the true next
  observation; for all actions except movement this is the cell the action was aimed at). Networks give the same four by decoding their
  predicted next observation. All arms use the most likely class, and the expected value for reward.
* **Tree refit cadence:** refit on all data seen so far when the number of real transitions reaches about 50k, 100k, 200k, 300k, 400k, 500k, 600k, 700k,
  800k, 900k (rounded to a whole rollout of 4096). Each model scores only data after its last refit. A coarser cadence is allowed only through an
  amendment based on timing, before any score is seen.
* **Settings not fixed here** (tree depth, number of rounds, learning rate, W2 optimiser) are written down in an amendment before any arm is
  scored: one setting per arm, no tuning on the log of seeds 7400-7401.
* **Headline = last 30 % of training** (updates 172-244, 299,008 transitions). Also reported: a learning curve near 50k / 100k / 200k / 400k / 700k
  (the 10 rollouts after each point) and the training wall time of every arm.

### Metrics

1. **Reward MSE ratio** as in TASK-044: MSE / MSE of predicting 0, over all steps.
2. **Inventory + intrinsics exact:** share of steps with all 16 values right. Steps that end an episode are **excluded** (as in `model_eval`): the environment
   returns the first observation of a new episode there. Their number is reported.
3. **DECIDING: success-prediction accuracy on deterministic events**, per event type and pooled over attempts, with counts. Episode-ending steps are excluded.

**Events.** The final event table is derived from logged data by a later task, before any arm is scored, in [EVENTS.md](EVENTS.md) (does not exist yet).
Principles fixed now:

* Included: crafting, placing, and collecting a resource whose outcome is not random. Excluded: sapling collection (probability 0.1) and every other
  random outcome, and outcomes that depend on a hidden value (hitting a cow or a hostile mob: its health is not in the observation).
* An *attempt* is an executed action of the type; for collecting, the collect action with that resource in front. Attempts with unmet
  preconditions count: they are the failures.
* Actions chosen while asleep are ignored by the environment. They are not attempts.
* *Success* is read from the logged pair of observations (inventory, intrinsics, cell in front), never from an arm's prediction. An attempt whose outcome
  cannot be read from it (e.g. drinking with the drink value already at its maximum) is excluded and counted.
* An arm's prediction is success if its own predicted inventory, intrinsics and front cell show the effect by the same rule. No arm gets a separate success head.
* A type that never fails (or never succeeds) in the log stays in the pooled figure; the pooled figure without such types is reported next to it.
* The table is the same for all arms and is an instrument of evaluation, never an input of a predictor.

### Decision

**OWNER'S LINE:** pooled accuracy **>= 0.95** AND reward MSE ratio **<= 0.30** AND inventory + intrinsics exact **>= 0.80**. Each is the mean of the two
seeds; both seeds are listed.

**ADDED VALIDITY CONDITION** (an addition to the owner's line, not part of it): pooled **success recall >= 0.95** (mean of the two seeds). Reason: failed
attempts may dominate, and "always fails" could then pass the accuracy line.

* **SUFFICIENT** = both are met.
* Only the owner's line is met: reported as **"owner's line met, validity condition failed"**.
* Information only: does any arm reach an accuracy of 0.998?

## E2: oracle Dyna at horizon 1, how much does more imagined data give?

`--dyna oracle`, `im_h` 1, `im_epochs` 2, `im_minibatches` 8, `im_start` 0.1. Seeds 7400-7403.

| arm | `im_envs` | ratio | imagined minibatch |
|---|---|---|---|
| C0 | - | no imagination | - |
| h1r1 | 4096 | 1:1 | 512 |
| h1r2 | 8192 | 2:1 | 1024 |
| h1r4 | 16384 | 4:1 | 2048 |

* Epochs and minibatches are fixed, so the number of optimiser steps is equal across ratios and only the data grow.
* 1:1 replicates `F_sim_sim` of TASK-041 (55.53, seeds 7100-7101, PC) on new seeds and without the unused v2 model.
* No GO line. Reported: every seed, means with SE, paired differences between arms.

## E3: the same with a gate, discarding what a predictor could not know

As E2 at **2:1**. Also at **4:1** if mean E2 (4:1) - mean E2 (2:1) > 1.0 `reward_pct` (on the seeds both have).

An imagined transition is **discarded** if

* **(a) unseen terrain:** the action is a movement that brings a cell into view which was never seen in this episode. Cells seen earlier in the
  episode count as known (map memory). Or
* **(b) a hostile mob is involved:** **E3-adj** = a hostile mob is adjacent to the agent; **E3-view** = any hostile mob is in view.

Definitions:

* **Hostile** = zombie, skeleton, arrow (3 of the 4 mob flags). These are the only ones that can reduce the agent's health, and they move at random. An arrow is
  not a creature but it carries the skeleton's damage. A cow does no damage and is not hostile.
* **Adjacent** = in one of the 8 cells around the agent's present cell, in that cell itself, or in the same area around the cell a movement would lead to.
  The second area is needed because mobs act after the agent: walking towards a zombie two cells away can cost health in the same step.
* **Decided before the outcome.** Every rule uses only the current observation, the action and the map memory, never the simulator's next state. Whether a
  movement is blocked follows from the target cell (block and mob flags) in the current observation. A blocked movement, or one chosen while
  asleep, shows no new cell. Cells beyond the world border are ordinary cells of the view. The map memory uses the position relative to
  the episode start, summed from the agent's own movements, and is cleared at episode end.
* **Discarded** = weight 0 in every term of the imagined PPO loss and in the mean and standard deviation of the advantage normalisation. The loss is averaged over the
  kept rows. Discarded rows are **not replaced**.
* Reported per run: the **effective ratio** (kept imagined transitions : real) and the **discard share per rule** ((a), (b), both).

**GO** = for E3-adj or E3-view (one configuration meeting both): mean `reward_pct` **>= 56.5** over the 4 seeds AND mean `score_pct` **> 16.77**.

**NO-GO** = anything lower. Learned-model imagination is then **closed for Phase 1 at this compute**, and the only next step is a written proposal for the
model-free off-policy recurrent learner (design (c) of `REDESIGN_PROPOSAL.md`).

## E4: how accurate must the predictor be? (only after GO)

The best E3 configuration (highest mean `reward_pct` among those that meet GO). In the imagined transition the success of a deterministic event (table
of EVENTS.md) is flipped with probability eps = **0.02 / 0.05 / 0.10**, in both directions. Seeds 7400-7403.

* *Success to failure:* the transition is that of the no-op action from the same state.
* *Failure to success:* the simulator steps from an edited state in which the preconditions hold; missing ingredients are not charged below 0.
* The reward follows the flipped outcome. The gate is decided before the flip. The realised flip rate per direction is reported.

Reported: `reward_pct` against eps (eps = 0 is the E3 run) and the **largest eps that keeps the mean >= 56.5**. That value **replaces the 0.30 MSE-ratio line** as
acceptance threshold in the next task (wrong success predictions on at most that share of attempts). If not even 0.02 keeps it, the threshold is
stated as "below 0.02, not resolved". A curve that is not monotone is reported as such.

## E5: where does the v2 observation model lose its gain? (optional, last)

Horizon 1, 1:1, reward from the simulator, v2 observation model trained as in TASK-041 (`wm_version` 2, `wm_steps` 16). Seeds 7400-7401.

| cell | from the simulator | from the v2 model |
|---|---|---|
| (i) `obssimvec` | inventory, intrinsics, **direction, light, sleeping, termination** | map (blocks and mob flags) |
| (ii) `obssimmap` | map (blocks and mob flags) | inventory, intrinsics, **direction, light, sleeping, termination** |

Direction, light, sleeping and termination always go **with the inventory and intrinsics**. Together the two cells then split exactly what `F_model_sim` took
from the model, and termination belongs with health. Compare with `F_model_sim` 49.83 and `F_sim_sim` 55.53 (TASK-041, other seeds) and, on
the same seeds and lane, with E2 1:1 and C0.

## Arm names and protocol labels (binding; another task registers them)

| experiment | arm name | protocol |
|---|---|---|
| E1 log run | `gru256+ln+skip+tp1+translog_diag` | `diag-translog` |
| E1 | `gru256+ln+skip+tp1+predab_W0_diag`, `..._W1_diag`, `..._W2_diag`, `..._X0_diag`, `..._X1_diag` | `diag-predictor-ab` |
| E2 | `gru256+ln+skip+tp1+dyna_oracle`, MLflow label suffix `+h1r1`, `+h1r2`, `+h1r4` | `oracle-diag-ratio` |
| E3 | `gru256+ln+skip+tp1+dyna_oracle+gateadj`, `...+gateview` | `oracle-diag-gate` |
| E4 | the E3 name with `+flip0.02`, `+flip0.05`, `+flip0.1` | `oracle-diag-flip` |
| E5 | `gru256+ln+skip+tp1+dyna_hybrid_oracle_obssimvec_rewsim`, `..._obssimmap_rewsim` | `oracle-diag-factorial` |

The E3 and E4 names do not state the ratio. It is read from `im_envs` in the stored config; a 4:1 run must not be averaged with 2:1 runs.

**Parameter count.** Neural arms: all trained modules in `params_total`, as before. Tree arms: `tree_values` = stored split values (feature index and threshold: 2 per
split) + leaf values (1 per leaf), summed over all trees of the last refit. It is reported separately and also added to `params_total`, so trees do not look free.

## Critical review

**Leakage and oracle use**

* E1 has no simulator access. The memory of W0-W2 and the latches of X1 use only steps before t. The logged next observation is used only as target.
* E2-E5 branch the simulator (P3). They are upper bounds and controls, never candidates.
* The gate of E3 names hostile mobs and the event table names events. That is **game knowledge inside an oracle control**. A candidate would need a learned
  gate or an owner's ruling under P5. GO does not settle this.
* (iii) **GO is an optimistic upper bound.** In kept transitions the simulator still supplies random cow moves, spawns, mobs that walk into view, remaining damage, hidden
  counters and changes of remembered cells. No predictor can know these.
* (ix) **E4 needs effects that never happened** (a failed action that succeeds). They come from the simulator with an edited state. This is knowledge
  inside an oracle control and never goes into a candidate.

**Can the evaluation fail?**

* (i) **Majority class.** An agent tries many impossible actions, so "always fails" may score high. Reported per type and pooled: majority baseline, success
  recall, failure recall, counts. The added validity condition covers the pooled case. A rare type (iron tools) can still be wrong while the pool passes.
* (ii) **0.80 exact may be close to or above what is reachable.** Hunger, thirst, fatigue and recovery are hidden float counters. Awake, they change a visible value
  about every 26, 21, 31 and 26 steps (craftax 1.7.0 source), together up to about 0.15 changes per step, which one observation cannot
  time. Saplings and mob damage come on top. The ceiling is **estimated from the log** and reported next to the line. The line does not move. If an arm fails
  only on this part, the report says so.
* X0 has no episode memory, and an achievement pays only once per episode. X0 may miss the reward line for that reason alone.
* (v) **Several chances at 56.5.** E3 has two variants, four with 4:1. With an SE of about 1.4 (oracle 2:1 in TASK-041), an arm with a true mean of 55 passes with
  probability about 0.14; one of two independent such arms with about 0.26. The number of variants is stated with any GO.
* **Noise.** 2-4 seeds. The STATE hazards call differences below about 3 `reward_pct` on 2-seed means noise. This applies to E5, to the E4 steps and to the 1.0 trigger
  for E3 at 4:1, which only decides whether more runs are made.

**Claims that would not follow**

* (iv) **The gate depends on the action.** Actions into unseen terrain never get an imagined gradient, so exploration is trained by real data only and the
  policy may drift towards known ground. A real gate would have the same bias, so E3 measures it rather than avoids it.
* (vi) **E3 against E2 is confounded:** fewer kept samples and different samples at once. "Hostile situations do not matter" does not follow. A control with random
  discarding at the same share would separate them; it is not registered and could be an exploratory follow-up.
* **E2 is not a pure test of data either.** A higher ratio means larger minibatches at equal steps and learning rate, and at horizon 1 all start points come from the
  same 4096 real states, so 4:1 mostly adds other actions from the same states. C0 also has fewer optimiser steps than the other arms.
* (vii) **Any Dyna gain is extra compute**, not "accuracy without scaling".
* (viii) **Trees against networks is not a clean contrast.** Trees refit on all past data; W0 has a 32k buffer. In the other direction, tree models are up to 100k
  transitions old when scored, while networks train after every rollout. A difference is not purely "trees against networks".
* X1 changes two things at once (relational features and memory). Crafting depends on the 8 cells around the agent, which no X1 feature states directly.
* E1 scores the policy's own actions, not imagined ones, and does not measure how fast a predictor runs inside imagination.
* (x) **Comparisons with TASK-041/044 numbers cross seeds and possibly hardware.** They are context, never paired.
* **NO-GO is a decision, not a proof.** It is measured at horizon 1 only. If E2 at 2:1 is itself below 56.5, the gate is not the cause, and the report says so.
  The conclusion for Phase 1 stays the same.

## Reading (fixed now)

| result | conclusion |
|---|---|
| E1: X0 sufficient | trees without engineered features; no P5 ruling needed |
| E1: only X1 sufficient | trees need the owner's P5 ruling on the relational features; otherwise the neural arm |
| E1: only W2 or W1 sufficient | the defect was the input representation (W2) or under-training (W1); trees are not needed |
| E1: none sufficient | the information is not in the observation or features; the predictor choice does not matter. Caveat (ii): not if the exact-match line lies above the reachable ceiling |
| E2: 4:1 not above 2:1 | PPO limits the gain at horizon 1; do not propose higher ratios |
| E3: GO | build the predictor chosen by E1 with map memory and gate; threshold from E4 |
| E3: NO-GO | close learned-model imagination for Phase 1; design (c) proposal only |

* If several E1 arms are sufficient, X0 comes first, then the neural arms, then X1. If W1 and W2 both are, W2 is taken only if its MSE ratio is at least 0.03 lower
  (rule of `REDESIGN_PROPOSAL.md`).
* If E3 gives GO and no E1 arm is sufficient, nothing is built; the case goes to the owner.

## Compute plan (estimates; the oracle arms are unmeasured on a T4)

| step | lane | runs | expected duration |
|---|---|---|---|
| E1 log run | PC GPU | 2 | about 8 min per seed |
| E1 W0 | PC GPU | 2 | about 10 min per seed |
| E1 W1 | PC GPU | 2 | about 25 min per seed |
| E1 W2, after the timing of 200 steps | PC GPU | 2 | 1-3.5 h per seed |
| E1 X0, X1 | PC, 8 CPU threads | 4 | hours |
| E2 C0 | Kaggle T4 | 4 | about 15 min each |
| E2 oracle | Kaggle T4 | 12 | 20-45 min each |
| E3 at 2:1 (and at 4:1 if triggered) | Kaggle T4 | 8 (+8) | 20-45 min each |
| E4, only after GO | Kaggle T4 | 12 | 20-45 min each |
| E5, optional | Kaggle T4 | 4 | 20-45 min each |

On Kaggle four runs go in parallel over two kernels. On these numbers E1 needs about 3.5-8.5 GPU-hours and E2-E5 with every option about 16-34.

**Reduction rule.** After the first 2:1 oracle run its wall time is measured and the total over both lanes is projected. Above **30 GPU-hours** reduce in this order
until the projection fits:

1. drop E5;
2. E4 on seeds 7400-7401 only;
3. E2 4:1 on seeds 7400-7401 only;
4. drop W1;
5. **never E3.**

Each reduction is recorded as an amendment. If W1 is dropped, a sufficient W2 can no longer be separated from "more training".

## Amendments

## Amendment 2026-12-23 23:25 JST: lane of E2-E5 (before any E2 result)

The Kaggle smoke run passed (`../2026-12-22_phase1_recovery/KAGGLE_COMPUTE.md`, first line `Lane status: WORKS`). **E2-E5, controls
included, run on the Kaggle lane** (private kernels, 2 x T4, one job per GPU) through `scripts/kaggle_predab.py`. Details and the compute
projection: [COMPUTE_PLAN.md](COMPUTE_PLAN.md).

## Amendment 2026-12-24 22:55 JST: lane of the GPU parts of E1 (before any E1 result)

No E1 result exists yet. The PC is set to `half` (`jobd pc`: no GPU jobs), so **the GPU parts of E1 (log runs, W0, W1, W2) run on
Kaggle T4** through `scripts/kaggle_predab.py`.

* The PC GPU may be used for a W arm only if `jobd pc` says `available`; both seeds of an arm run on the same lane, and the lane is
  recorded per result file.
* Tree arms (X0, X1), the event report and the unit tests stay on the PC CPU within the `half` limits (at most 8 threads in total
  and about 17 GB RAM).
* All arms read the same log of a seed, proven by its sha256, so predictor scores stay comparable. Wall times of different
  hardware are not compared.
* The W2 timing gate stays 0.4 s per step, measured on the GPU that would run it. If it is exceeded on a T4, W2 is reported as
  "not run on T4, PC timing open", not as a failed model.
* No decision line changes.
* Two E3 smoke jobs (`t046_e3_smoke_adj`, `t046_e3_smoke_view`) ran on the PC GPU on 2026-12-24 at 00:05 and 00:09 JST while the
  setting read `half`. They are not results.

## Amendment 2026-12-24 23:42 JST: settings of the tree arms X0 / X1 (before any arm was scored by them)

No score of a tree arm exists. Values are the example values of the task, chosen without looking at any score; no setting was compared.

* XGBoost: `xgboost-cpu` 3.5.0, `tree_method` hist, depth 8, eta 0.2, 200 rounds, `max_bin` 256, seed 0, all else default. The same for every target and both arms.
* Reward: **one squared-error regressor**; its output is the expected value.
* Inventory and intrinsics: a classifier of the **change** per slot (binary or softmax over the changes present in the training rows; one class only
  = constant), most likely class. Front cell: softmax over the classes present. Episode-ending steps have weight 0 in every target but the reward.
* Storage: integers in a sparse (CSR) matrix. Counts instead of count / 10, light level as round(255 x). A zero of a 0/1 column is not stored
  (XGBoost "missing", the same partition); a zero of any other column is stored.
* X1 latches as registered above (a change of the inventory, not of the front cell). They replace the learned latch of model v3, which trees cannot train.
* **Cadence unchanged** (all 10 refits). Timing, first 100,000 transitions of seed 7400, 4 threads, 50 rounds, nothing scored: one fit of every
  target 26 s (X0) and 28 s (X1). Four times the rounds and 4.6 million fit rows over 10 refits give at most about 1.4 h per arm and seed.
* While the PC is set to `half` (8 threads for all jobs) each seed runs with 3 threads, so 2 stay free for other tasks.

## Amendment 2026-12-26: owner ruling on the X1 features (after all results)

The text above is the pre-registration and is left unchanged; its label "P5-pending: owner ruling needed" is closed. Owner ruling of 2026-12-26:
the relational features of X1 (cell in front of the agent, per-class counts of cells in view, latch-style episode memory) are admissible, and X1
is the selected predictor for the later open-loop phases. The label is now "P5: admissible (owner ruling 2026-12-26)". There is no ruling on `rs0` or on a map memory.
No registered line, result or reading changes. The stored result JSONs keep the old label.
