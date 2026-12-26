# Architecture redesign proposal for G1.2 (2026-12-23)

Task: TASK-20261222-045 (queued). **A hypothesis with a test, not a result.** Nothing here is implemented or run. No gate is claimed.

**Update 2026-12-25 (the text below is unchanged):** stage 1 was run in TASK-20261223-046 on seeds 7400-7401. W2 meets both stage-1 lines (reward
MSE ratio 0.249, inventory+intrinsics exact 0.897); W1 does not (0.431, 0.765). Stage 2 was not run: E3 of that task is NO-GO, which closes
learned-model imagination for Phase 1. Kaggle works since 2026-12-23. See
[RESULTS.md](../2026-12-23_predictor_ab_oracle_limits/RESULTS.md).

**Update 2026-12-26 (the text below is unchanged):** design (c) was tested in TASK-20261226-047 as a baseline. NO-GO at stage 1: the best of eight configurations has
36.43 / 7.94 against lines of 54.0 / 16.77 (2 seeds). See [RESULTS.md](../2026-12-26_offpolicy_recurrent/RESULTS.md).

**Why this document and not the final block.** The block needed three conditions. Two failed: no arm is qualified
(`../2026-12-22_reward_memory/RESULTS.md`, Tuning: "NOT QUALIFIED", acceptance test failed) and Kaggle does not work
(`KAGGLE_COMPUTE.md`: `bad_token_format`). With no qualified arm, the audit condition has nothing to apply to. Seeds 192-201 / 574-583 are unused.

**Recommendation in short.** Replace the one-step world model by a small tokenised, block-causal model of the last 16 steps, train it about
8 times harder than before, and start imagination only after 200k real steps. Test first whether the harder training alone does the job.
GO needs a mean of at least 56.5 `reward_pct` on seeds 7400-7403.

Metrics are `reward_pct / score_pct` at 999,424 env steps unless labelled. Sources: `T026`, `T027`, `T028`, `T041` as defined in `STATUS.md`;
`T043` = `../2026-12-22_reuse_equal_steps/RESULTS.md`; `T044` = `../2026-12-22_reward_memory/RESULTS.md`;
`Dedieu` = Dedieu et al. 2025, arXiv 2502.01591v3 (image observation; ours is symbolic). Reference ids from MASTER_GUIDANCE: `MFRL_best`
55.49 / 16.77 (55.6M parameters) and `MBRL_fast` 67.42 / 27.91 (58.5M), Table 1, no caveat ids. Other Dedieu numbers below come from the paper
text and tables; they are not in the reference block and set no gate.

## 1. What the evidence rules out and what it leaves

G1.2 needs mean - 2 SE > 55.49 and > 16.77. Best clean block: GRU-TP+LP 49.61 +- 0.55 / 19.88 (T027). Only reward is short, by about 7 points.

| question | evidence | verdict |
|---|---|---|
| Capacity | width x2: 48.93 vs 48.83 (T026); again no gain in T027 | ruled out for this learner at the widths tried. A width-768 lead (54.35, 4 tuning seeds, T027) depends on the P5-contested rs0 and is unconfirmed |
| Tuning | ten single knobs (T026) and the P5-clean levers (T027): nothing beyond noise | ruled out |
| More fresh data | 2M steps: 60.41; oracle Dyna at 1M real steps: 56.90 (1:1) and 60.53 (2:1), control 48.76 (T028, T041) | **closes the gap**, but the oracle uses the simulator (P3): an upper bound, never a gate |
| Reusing old data in PPO | K = 2 at equal optimiser steps: -2.91 +- 0.56, below the control on 4 of 4 seeds (T043) | closed for this PPO+GRU learner; learners designed for replay are not covered |
| Learned one-step model | full Dyna 37.81 to 43.71 (T041); learned reward with simulator observations 41.57 (v2), 46.92 (v3), same-seed control 49.28 for v3 (T044) | fails as built |

**Reward-head diagnostic (T044): explanation A or B?** MSE ratio = MSE / MSE of predicting 0; lower is better.

| head | MSE ratio | predicted reward on events |
|---|---|---|
| R_v2 (old) | 0.655 | 0.38 |
| R_B (rare-event loss) | 0.546 | 0.47 |
| R_mem (B + admissible episode memory) | 0.517 | 0.51 |
| R_oracle (B + true achievement vector) | 0.498 | 0.51 |

* **A, history is missing from the observation: real but small.** The true vector gains 0.05 with the event loss and 0.01 without it.
* **B, rare events: the largest single effect (0.11), still below its pre-registered threshold** (+0.09 on events, 0.15 required).
* **Neither is the main cause.** Even R_oracle predicts 0.17-0.82 on crafting, placing and collecting stone or wood, which should be close to 1
  given the visible map, the inventory and the achievement vector. The model does not learn reliably *whether an action succeeds*.
* The observation model has a similar defect: inventory and intrinsics are exactly right in only 0.65 of the steps (T041). Part of that may
  be irreducible from one observation (hidden counters); the share was not measured.

**What is left: the model was hardly trained, and imagination started too early.** This comparison is new here. It is computed from the configs, the result
files and Dedieu Table 5. It is an observation, not a tested cause.

| | ours (L2, v3) | Dedieu `MBRL_fast` |
|---|---|---|
| model training samples per real transition | 16 x 1024 / 4096 = **4** | 500 x 48 x 20 / 4608 = **104** |
| model replay buffer | last 32,768 transitions | last 128,000 |
| imagination starts at | 100k steps | 200k steps |
| imagined : real steps after that | 1:1 (oracle also 2:1) | 150 x 48 x 20 / 4608 = 31:1 |
| input structure | view flattened after a CNN | one token per map patch, attention |

* In the first tenth of training, just before our imagination started, L2 predicted 0.05 / 0.07 on reward events and got 0.08 / 0.09 of the
  inventories right (`dyna_diag`, seeds 7100 / 7101). At the end the evidence is mixed: L2 was nearly flat over the last third (events 0.31-0.38), v3 was
  still rising (0.40 to 0.43 and 0.41 to 0.51). So more training may not be enough, which is why it is tested separately (W1 below).
* Dedieu's ablations point the same way: imagination from step 0 gives 33.54 instead of 67.42; patch tokens add 15.6 (43.36 to 58.92);
  the fixed tokenizer adds 6.0; block teacher forcing 2.5.
* Their model sees only 20 steps, so it cannot know the full achievement history either. That agrees with A being minor.

## 2. Candidate designs

Common to all: 1345-d symbolic observation, environment reward unchanged, at most 1M env steps, sampled policy, all trained modules in
`params_total`. Any gain is **extra compute per real step**, not "accuracy without scaling".

### (a) Tokenised sequence world model with Dyna (family of `MBRL_fast`)

**Plain terms.** Learn p(next observation, reward, end | last 16 observations and actions). Let the current policy act inside it from
observations it really visited, and train the policy with PPO on those imagined steps as well as on the real ones.

* *From the 4th/5th idea.* Keeps: the block mask (free attention within a set, causal over time;
  `build_decision_attention_mask`), which has the same form as block teacher forcing; separate embeddings per channel; next state computed after the
  action is chosen; the local time window (`restricted_local_causal_attention`) and a compressed episode memory, here in the tested latch form of
  model v3. Drops: S + W_res[A] as the transition (an effect that ignores preconditions is exactly the observed error), beam search, noise
  injection, validity head, macro/micro heads and candidate tokens.
* *Cost.* About 1.0M model parameters (estimate), so `params_total` about 2.3M and 0.88M deployed. 10 to 20 times the training time of GRU-TP.
* *Could reach 56.5 because* the same update with perfect data reaches 60.53, and the reference gains 11.9 over its own model-free agent.
* *Could fail because* 56.5 needs 66 % of the oracle's 2:1 gain (7.74 of 11.77) and no learned model of ours has had a positive gain yet.
  The reference trains its model 3 times harder than planned here, imagines 15 times more, and reports 759 minutes on 8 H100 GPUs. History,
  the feature that gives the family its name, is also the part our evidence supports least; tokens and training volume are supported better.

### (b) Value-equivalent / latent model (no predicted observations or reward events)

**Plain terms.** Learn a latent g(h, a) such that a value head on it matches the observed return. Without a predicted reward, value(g(h, a))
estimates the return after taking a in h. **That is a Q-function.** One step of planning with it is picking the action with the highest Q.

* *Keeps* the transition after the action and, for multi-step use, beam search on learned values. *Drops* everything that decodes states.
* *Cost.* About 0.3-0.6M extra parameters and little compute; much more if search runs at every decision.
* *Why it could work.* It wastes no capacity on irrelevant map cells.
* *Why it probably does not.* It creates no new policy-fresh reward information, the only thing shown to close the gap. Its targets are the
  same rare rewards, so explanation B is hidden, not solved. The nearest test, the latent-prediction auxiliary, gave +0.28 +- 0.60 (T027), and the
  contrastive reward-event auxiliary hurt (T026 report). A variant that also predicts reward (MuZero style) meets the same failing reward head.
* **Rejected as a separate route:** reduced to plain terms it is (c) with an auxiliary loss.

### (c) Off-policy learner with a high update-to-data ratio, no model

**Plain terms.** Store all real transitions and train a recurrent Q-function on each of them many times (n-step targets, target network,
burn-in for the GRU state, periodic resets).

* *Keeps* the GRU encoder. *Drops* PPO, the world model and all 4th/5th-idea modules.
* *Cost.* 1-2M parameters (estimate). Compute similar to (a) or lower. The simplest code.
* *Could reach 56.5 because* it has no model error, and Dedieu (section 3.4) cites work in which one-step Dyna is no better than replay.
* *Could fail because* there is no upper-bound control as for (a) and no result on this benchmark at 1M steps known to us. Our two replay tests
  lost score, though inside PPO, so they do not test this. A Q-learner acts greedily by nature; EP-A needs a sampled policy, so the
  sampling rule (e.g. softmax temperature) must be fixed before evaluation.
* **Fallback**, if (a) gets a no-go.

### Critical-review check

| check | (a) | (b) | (c) |
|---|---|---|---|
| answer leakage | none if the memory at t uses only steps before t and is cleared at episode end (test required) | none | none |
| oracle at decision or training time (P3) | none: starts are stored *observations*, never copied env states; the policy acts without the model | none | none |
| executed transitions only (P4) | yes for model training; imagined steps come from the model | yes | yes |
| game knowledge (P5) | one token per cell / inventory slot is the observation format. Two generic priors to disclose: latching memory and the event split at r >= 0.5. **Not copied:** the reference's binary reward target that drops the +-0.1 health terms, which would raise the rs0 question | none | none |
| steps counted (P10) | 999,424 real; imagined steps reported separately | same | same |
| parameters counted (P11) | model included | model included | target network reported |
| can the test fail? | yes: fixed line on policy score in the real environment. Model accuracy alone proves nothing | yes | yes |
| claim that would not follow | "history helped", unless it beats the equally trained one-step model | "planning helped", when it is only a Q-function | "same compute as PPO" |

## 3. Recommendation: design (a), in a small form

**Model W2.** Each step is 83 tokens (63 map cells, 12 inventory, 4 intrinsics, direction, light, sleep, action), width 128. Three layers, each with attention
within the step, causal attention over the last 16 steps, and an MLP. Every token predicts its own next value in parallel. Reward and
end are read from the action token plus the 64-unit episode memory, with the event loss of R_mem. The policy stays GRU-TP, unchanged.

**Training.** 128 model steps x 1024 transitions per update (32 samples per real transition; before: 4), buffer 128k. Imagination from 200k
steps, horizon 16, 2:1. The ratio is 2:1 because the 1:1 oracle (56.90) leaves no room for model error.

### Cheapest deciding experiment

Tuning seeds 7400-7403 only, protocol `EP-A-tuning`, craftax 1.7.0 for every arm, one configuration, one attempt. Pre-register before running.

**Stage 1: is the model good enough? Seeds 7400-7401, no imagination.** Three models learn from the same GRU-TP rollouts; each is scored on
the next rollout before training on it (last 30 %, as in T044).

| model | purpose |
|---|---|
| W0: v3 as in T044 | anchor (expected MSE ratio about 0.52) |
| W1: v3 with the training volume and buffer of W2 | **control: was it only under-training?** |
| W2: tokenised sequence model | the proposal |

* **Go to stage 2** if W1 or W2 has a mean reward MSE ratio **<= 0.30** and inventory + intrinsics exact **>= 0.80**. Otherwise **no-go**: stop.
* If both pass, W2 is used only if its MSE ratio is at least 0.03 lower than W1's. Otherwise W1 is used, and the claim that a new model architecture is
  needed is **refuted**. If only one passes, it is used.
* Where 0.30 comes from: the ratio fell from 0.655 to 0.517 while the loss against the control shrank from -6.76 to -2.35. A line through these two
  points crosses zero near 0.44 and gives about +4.6 at 0.30. Two points on different controls are weak support, so both values are design
  choices. The ratio cannot reach 0: sapling collection succeeds at random (0.1) and alone accounts for about 0.08.
* Also reported: both values at 200k-300k steps (what imagination would start from) and accuracy over 16 free-running steps.

**Stage 2: does it raise the score? Seeds 7400-7403.** Full Dyna with the chosen model against GRU-TP re-run on the same seeds. No simulator use.

* **GO: mean `reward_pct` over the 4 seeds >= 56.5 and mean `score_pct` > 16.77.** Then propose the pre-registered final block to the owner.
* **NO-GO: anything lower**, including a clear gain that stays under 56.5. Learned-model Dyna is then closed for Phase 1 at this compute, and (c) is next.
* Every seed and the paired difference are reported either way. A GO is not a pass: gains on tuning seeds have shrunk on fresh seeds before (T027).

A no-go is the more likely outcome in my judgement: the model must improve by a wide margin twice (stage 1, then 66 % of the oracle gain).
The test is still worth its cost, because stage 1 is cheap and settles the open training-volume question.

### Compute (estimates, nothing measured for W2)

Basis: GRU-TP trains in 372-481 s on the PC GPU (T044). The five-head diagnostic took 1226-1258 s, i.e. about 0.04 s per v3 model step. W2 needs about 0.4 TFLOP per
model step, assumed 0.1-0.2 s on the RTX 3060 Ti. 244 updates x 128 = 31,232 model steps per run.

| item | runs | PC (one GPU job at a time) |
|---|---|---|
| Stage 1 | 2 (W0, W1 and W2 in the same run) | 1.7-2.4 h each, **3.5-5 h** |
| Stage 2 with W2 | 4 + 4 controls | 1.3-2.2 h and 0.15 h each, **6-9.5 h** |
| Final block, only after GO and owner authorisation | 10 + 10 controls | **15-24 h** |

* Kaggle: not usable now. If repaired, four T4s in parallel (as in T028) would take about 2 h for stage 2 and 4-8 h for the final block. This assumes
  a T4 is as fast as the PC GPU, which was not measured. The weekly quota is unknown. The experiment does not need Kaggle; the PC is enough.
* The PC has about 4 GB of free GPU memory. The buffer must hold integers (about 150 bytes per step, 20 MB in total), not the current float layout.
  `run_epa_mini.py` has no checkpoint within a seed; runs of 2 h make one advisable.
* First step of an implementation: time 200 model steps of W2. If a step takes more than 0.4 s, stop and revise before any 1M-step run.

**Before any gate run:** pin craftax and use one version for all arms (audit defect 8), write `gate_id` (4), and fix the ignored `rew_small` and `ent_final` in the
Dyna path (3). The owner has to know the two generic priors in the P5 row.

## 4. What is not proposed, and why

* **Router plus experts (ALUMINUM MoE).** Its goal catalogue and rules are a tech tree (P5), its target scan is privileged (P3), and per-expert budgets break
  the 1M total (P10). A purely learned gate only adds capacity and splits scarce data. It has no monolithic control. See `STATUS.md` section 4.
* **Image modality.** It adds a perception problem to an observation that already states map and inventory, and costs more compute. No measurement
  suggests that modality is the limit. This is reasoning, not a test.
* **More tuning of GRU-TP.** Null twice (T026, T027). The gap is about 7 points; the knobs moved about 1.
* **More memory or loss changes on the one-step model.** R_oracle (0.498) is the ceiling there and R_mem is already at 0.517. W1 is not such a change:
  it only asks whether the same model was under-trained.
* **More replay inside PPO.** Closed by T043.
* **rs0 or a binary reward target.** Waits for the owner's P5 ruling.
* **A 58.5M-parameter copy of the reference.** Most of its size is the policy (55.6M of 58.5M), and its stated cost is about 100 H100-hours per
  experiment (759 min x 8 GPUs, if the time refers to all eight).
