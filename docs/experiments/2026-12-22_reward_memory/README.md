# Reward model with episode memory for Dyna (pre-registration, written before any result)

Plan task c1a, "Phase 1 recovery (rev. 3)". It follows docs/experiments/2026-11-25_dyna_g12 (TASK-20261125-041), where the learned reward
model blocked the admissible Dyna: predicted reward on true achievement steps was 0.30-0.38 (true about 1), and the horizon-1
factorial cell with simulator observations and model rewards (`F_sim_model`) scored 41.57 against 48.34 for the same-seed control C0.
No gate is pursued here. Every run is tuning or diagnostic.

## Question

* (A) *Missing information*: Craftax-Classic pays an achievement once per episode and the observation does not show which are done, so
  reward is not a function of (observation, action).
* (B) *Rare events*: about 1 % of steps carry an achievement, so the head is under-trained and the two-hot target smears them.

## Critical review

* **The simplified problem.** Reward event = "something achievement-like happens now" AND "it has not happened in this episode". The
  first factor is in (o, a), up to environment randomness. The second is a function of the episode's past (o, a, o'), so it is learnable in
  principle without hidden input. The idea is not circular.
* **Predicted reward on events is not a sufficient metric.** A head that always predicts 1 scores 1.0 on it. A *calibrated* head without
  memory must score low on it, because the same (o, a) also occurs on repeats. It is therefore read together with precision/recall and
  the squared error, which is a proper score. Selection uses the squared error.
* **A value below 1 is not automatically an error.** Some events are random given (o, a) (e.g. a probabilistic drop, damage to a mob). R_oracle
  measures this floor; the target is R_oracle, not 1.
* **Positive weighting (B) distorts probabilities.** A weight w multiplies the learned odds by w. The head corrects this analytically
  (the calibrated logit is trained as logit + ln w), otherwise a "gain" on events would only be a bias toward predicting events.
* **Leakage.** The memory at step t is computed from transitions of the same episode that ended before t. It never contains r_t, o_{t+1} or
  any later step, and it is cleared at termination. Past rewards are not fed to it (they would be admissible, but the task specifies
  (obs, action)). The held-out rollout is scored before any model trains on it.
* **Oracle use.** The true achievement vector is read by the R_oracle heads, and by the per-achievement breakdown of the diagnostic (a
  measurement, not an input). `DynaTrainer` has no option that feeds it to a model. `F_sim_model` branches the simulator
  for the next observation and termination, so it is oracle-diag, never EP-A.
* **P5 (no game knowledge).** No achievement identity, count, hierarchy or shaping is given to an admissible head. Two generic priors are used
  and disclosed: (1) memory units that *latch* (once raised they stay raised until the episode ends); (2) reward is split at r >= 0.5 into
  "event" and "other". Both are motivated by how this reward looks. They name no achievement, but the owner should know they exist before
  a gate run.
* **What a pass can show:** at horizon 1 and with true next observations, the learned reward no longer costs score relative to not
  using Dyna. **What it cannot show:** that the fully learned Dyna beats C0 (the observation model costs about 5.7 reward by itself), or
  anything about G1.2. Two seeds give a coarse test: the SE of the paired difference was 0.6-1.1 in TASK-041.
* **Cost.** Dyna gains come from extra compute, not parameters. The model's parameters, memory included, count in params_total.

## Heads (same trunk, same optimiser, 16 steps/update, batch 1024, last 8 real rollouts, as L2 of TASK-041)

| head | class | reward loss | extra input |
|---|---|---|---|
| R_v2 | admissible (current) | two-hot over 31 bins | none |
| R_B | admissible | event logit (positive weight 10, calibrated) + two-hot value given event / no event | none |
| R_mem | admissible | as R_B | episode memory, 64 units |
| R_oracle | **oracle-diag** | as R_B | true achievement-unlocked vector before the step |
| R_oracle_v2 | **oracle-diag** | as R_v2 | the same vector, through the input path that L4 used |

These are the three admissible variants allowed; no other admissible variant will be tried. The second oracle head completes a 2 x 2 design
(loss x information) that separates A from B.

**Memory.** A one-gate recurrent unit, i.e. a GRU whose candidate is fixed at 1: `m' = m + u (1 - m)`, `u = sigmoid(MLP(o, a, o'))`, cleared on
termination. It is trained by backpropagation through the whole 8-rollout window (512 steps), starting from the state stored at the window
start, and carried across rollouts. Reason for this unit instead of a full GRU: it has to hold a few bits for hundreds of steps with
about 500 events in the window, and a full GRU would first have to learn retention.

**Imagined reward of the new model** (`wm_version=3`): the expectation, not a sample. It gives the same expected advantage with less noise. v2
sampled, so this is a second difference from the v2 cell of TASK-041.

## Protocol

* **Diagnostic**: seeds 7190 and 7191 (tuning), 999,424 env steps, policy = plain GRU-TP (the C0 recipe, no imagination). All five heads
  are trained and scored on the same rollouts. Label `oracle-diag-reward-heads`, role diag. Numbers are pooled over the last 30 % of updates.
  Reported: predicted reward on events (r >= 0.5), precision and recall at P(event) > 0.5, average precision, MSE / MSE of predicting 0.
* **Reading** (fixed now; "on events" = mean predicted reward on true events):
  * A is supported if R_oracle_v2 - R_v2 >= 0.15 on events and the MSE ratio falls. B is supported if R_B - R_v2 >= 0.15 and the MSE ratio falls.
    Both or neither can hold.
  * The memory works if R_mem closes at least half of the MSE gap between R_B and R_oracle.
  * Best admissible head = lowest mean MSE ratio over the two seeds. It becomes the model of the acceptance test.
* **Acceptance test** (fixed by TASK-041): `--dyna hybrid`, `im_h=1, im_envs=4096, wm_steps=16, hybrid_obs=sim, hybrid_rew=model`, seeds
  7100-7101, label `oracle-diag-factorial`. **PASS = mean reward_pct over the two seeds >= mean of C0 on the same seeds, re-run on the same
  machine.** One attempt. Per-seed numbers are reported either way.
* Seeds 192-201 and 574-583 and all seeds below 1000 are not used. Failed or OOM runs are recorded.
