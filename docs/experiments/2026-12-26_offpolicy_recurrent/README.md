# RQ: an off-policy recurrent Q-learner for G1.2 (pre-registration, written before any result)

Task: DPOD TASK-047. Written 2026-12-26, before any RQ code or run exists. The text above "Amendments" is not edited after the commit; later changes are dated amendments.

**Question: does a model-free off-policy recurrent Q-learner reach G1.2 at 999,424 env steps?**

**What this is not.**

* It is a **baseline gate attempt**. RQ contains none of the architecture's own parts: no 4th/5th-idea module, no candidate tokens, no beam search, no world model. A pass would close the
  gate's numbers with a pure-RL learner. It would say nothing about the proposed architecture.
* **Any gain is extra compute per real step, not "accuracy without scaling".** The control trains on each real transition 4 times; RQ trains on it 8, 32 or 128 times.

Metrics are `reward_pct` / `score_pct` as defined in `../../core/MASTER_GUIDANCE.xml`. Design (c) of
[REDESIGN_PROPOSAL.md](../2026-12-22_phase1_recovery/REDESIGN_PROPOSAL.md) is the origin; it became the next step after the NO-GO in
[TASK-046](../2026-12-23_predictor_ab_oracle_limits/RESULTS.md).

**Expectation, stated in advance: NO-GO is the more likely outcome.** The best clean arm so far has 49.61 +- 0.55 (TASK-027), so 56.5 needs about +7. No positive control shows that replay
can give this. The +11.8 of the 2:1 oracle in TASK-041 came from new simulator data, not from replayed data.

## 1. Literature

Read on 2026-12-26; numbers are copied from the papers' text, not from memory. None of them is a gate reference. Crafter is not Craftax-Classic (caveat C1).

| source | what it reports | used here for |
|---|---|---|
| R2D2, Kapturowski et al., ICLR 2019 (OpenReview r1lyTjAqYX; the "under review" PDF was read) | n-step double Q-learning with n = 5; sequences of 80 steps, overlap 40, burn-in 40; stored recurrent state plus burn-in "combine beneficially"; both networks are unrolled on the same sequence; value transform h(x) = sign(x)(sqrt(\|x\|+1) - 1) + eps x; gamma 0.997, lr 1e-4, batch 64 sequences | stored state, burn-in, n |
| Primacy bias, Nikishin et al. 2022, arXiv 2205.07802 | resets with the buffer kept: SPR on Atari 100k, IQM 0.380 to 0.478; effect grows with the replay ratio (over 40 % for SPR at 4 updates per step, over 100 % for SAC at 32); optimiser statistics are reset too | resets |
| SR-SPR, D'Oro et al., ICLR 2023 (poster, and as described in BBF) | resets allow replay ratios "as high as 16"; encoder moved 20 % towards a random target, later layers fully reset; BBF Table A.1 lists IQM 0.631 | high ratio only together with resets |
| BBF, Schwarzer et al. 2023, arXiv 2305.19452v3 | replay ratio 8, IQM 1.045; encoder moved 50 %; reset every 40k gradient steps; n decays from 10 to 3; AdamW weight decay 0.1, whose benefit grows with the ratio; an EMA target network is "critical" | reset strength, weight decay, EMA target |
| PQN, Gallici et al., ICLR 2025, arXiv 2407.04811v5 | LayerNorm with l2 regularisation stabilises TD; **full Craftax at 1B steps**: PQN-RNN 16 % against PPO-RNN 15.3 % of the maximum; lr 3e-4 with decay; epsilon-greedy | LayerNorm torso, lr |
| Munchausen RL, Vieillard et al. 2020, arXiv 2007.14430 | softmax policy over Q with temperature 0.03 inside the targets, for all its Atari experiments; its main agents still act epsilon-greedily. No source read here acts by softmax at a scheduled temperature: that rule is ours | order of magnitude of the temperature |
| Hafner 2021, arXiv 2109.06780, Table 1 | **Crafter, 1M steps, images**: Rainbow score 4.3 +- 0.2, PPO 4.6 +- 0.3 | the nearest published replay Q-learner: no better than PPO |
| SCALAR, arXiv 2603.09036, Table 1 | **Craftax-Classic at 10^9 steps**: PQN-RNN collects the diamond in 46.9 % of episodes, PPO-RNN 40.9 % | recurrent Q-learning can work in this environment, at 1000 times our budget |
| Dedieu et al. 2025, arXiv 2502.01591v3 | Table 1, `MFRL_best`: 55.49 +- 1.33 / 16.77 +- 1.11 (55.6M parameters, image observation). Its text cites work in which one-step Dyna "is no better than MFRL with experience replay" | gate reference; motivation |

* **No result was found for an off-policy replay Q-learner on Craftax-Classic at 1M steps.** This rests on three web searches and the papers above; it is not proof that none exists.
* The replay ratios of these papers count gradient steps per env step at their own batch size. Ours counts trained transitions (section 3). The two are not the same number.
* R2D2, SR-SPR and BBF were tuned on Atari. That their settings transfer is an assumption.

## 2. Learner (fixed frame, set by the owner)

* **Network:** torso of GRU-TP, `gru256+ln+skip`. The actor is replaced by a Q head of the same shape (512 -> 256 -> 17, LayerNorm, last-layer init scale 0.01). There is no critic and no dueling head.
* **Data:** replay of **all** real transitions, as sequences with burn-in. Environment reward unchanged.
* **Acting = evaluation:** a ~ softmax(Q(h, .) / temperature), never greedy. Evaluation uses the final temperature and the final online parameters.
* **Not used:** simulator branching, imagination, game knowledge, `rew_small`, a binary reward target.
* **Parameters:** `params_total` = trained parameters; the target copy is reported separately.

| | with the auxiliary (`+tp1`) | without | GRU-TP control |
|---|---|---|---|
| `params_total` | 1,121,237 | 879,763 | 1,254,358 |
| `params_deployed` | 879,763 | 879,763 | 879,763 |
| target copy (not trained, reported as `params_target_copy`) | 879,763 | 879,763 | - |

These counts are computed from the shapes in `src/model/epa_policies.py`. A code count that differs is a defect.

## 3. Every setting

"Collection c" = the c-th block of 4096 real transitions, c = 1..244. Fields belong to `RQConfig`. Do not name fields `n_steps` or `batch`: both are MLflow aliases of other parameters.

| item | field | value |
|---|---|---|
| env steps | `total_steps` | 1,000,000, i.e. exactly **999,424 = 244 x 4096** |
| parallel envs, collection length | `num_envs`, `num_steps` | 64, 64 (as the control) |
| trained steps per sequence | `seq_len` | 32 |
| burn-in | `burn_in` | 16 (no gradient) |
| n-step | `nstep` | 5 |
| discount | `gamma` | 0.97 (as the control) |
| target | - | n-step double Q: argmax by the online network, value by the target network |
| target scaling | `value_transform` | "none": no transform, no normalisation |
| Q loss | - | 0.5 x squared error, mean over the trained transitions |
| target network | `target_ema` | EMA of the online parameters, 0.005 per optimiser step |
| optimiser | `weight_decay`, `adam_eps` | AdamW, betas 0.9 / 0.999, eps 1e-5; decay 0.1 on weight matrices only (not on biases or LayerNorm) |
| gradient clipping | `max_grad_norm` | 10.0, global norm |
| learning rate | `lr`, `lr_final`, `lr_decay_from` | 3e-4 for c <= 183 (0.75 x 244), then linear in c to 3e-5 at c = 244; no warm-up |
| batch | `batch_seqs` | 64 sequences = **2048 trained transitions** per optimiser step |
| start of learning | `learn_start` | after collection 5 (20,480 env steps); collections 1-5 act uniformly at random and are counted |
| replay | - | capacity 999,424, nothing is dropped; uniform with replacement, no priorities |
| temperature | `temp_start`, `temp_final`, `temp_frac` | 0.05 at c = 6, geometric to 0.01 at c = 122 (half of the run), then constant 0.01 |
| update-to-data level | `utd` | U = 8, 32 or 128 |
| resets | `reset_at` | off: (); on: after collections (49, 98, 147) = 200,704 / 401,408 / 602,112 env steps |
| reset strength | `reset_shrink` | 0.5 for the torso |
| auxiliary | `tp_coef`, `tp_hidden` | 0 or 1.0; hidden 128 |
| refresh of stored GRU states | `refresh_every` | 8 collections |
| evaluation | - | first episode of 256 fresh envs, default episode limit, evaluator of `epa_harness.py` |

**Update-to-data ratio, exact definition.** After each collection c = 5..244 (240 phases) RQ makes 2U optimiser steps of 2048 trained transitions, i.e. U x 4096. **U = trained transitions, without
burn-in and without the n-step tail, per newly collected real transition.** Over the whole run the ratio is U x 240/244. Uniform sampling trains early data more often than late data; U is an average.

| level | optimiser steps per phase | optimiser steps per run | trained transitions | whole-run ratio |
|---|---|---|---|---|
| U = 8 | 16 | 3,840 | 7,864,320 | 7.87 |
| U = 32 | 64 | 15,360 | 31,457,280 | 31.48 |
| U = 128 | 256 | 61,440 | 125,829,120 | 125.90 |
| control (PPO, 4 epochs) | 32 (batches of 512) | 7,808 | 3,997,696 | 4 |

**Order inside a collection:** collect; if due, reset; 2U optimiser steps; if due, refresh the stored GRU states.

**Sequences.** Each env is one continuous stream. A window starts at a multiple of 16 and has 16 burn-in + 32 trained + 5 tail steps = 53. A window is valid if its start + 53 does not exceed the stream
length. Every inner transition lies in exactly two windows. The newest 16 steps of each env wait for the next collection. The first 16 and the last 16 steps of each stream (2048 of 999,424
transitions) are therefore never trained; this is accepted.

**Episode ends.** The GRU state is set to zero after every `done`, in acting, burn-in, training and refresh. An n-step sum stops at the first `done` and does not bootstrap. A window that
crosses an episode end is kept. The 10,000-step limit counts as an end, as in the control.

**End of a sequence.** The 5 tail steps supply the rewards and the bootstrap observation, so all 32 trained steps have full 5-step targets. Tail steps carry no loss.

**GRU state at the start of a window.** The state stored at acting time is used (one per 16 steps), then both networks run the burn-in from it with their own parameters. Stored states go stale, most
of all across a reset. So a forward sweep of the current online network over the whole buffer recomputes them after the phases c = 8, 16, ..., 240 and after each reset phase. The sweep also replaces the live
acting state. It trains nothing, uses no env step, and its forward passes are not in U.

**Reset.** The Q head and the auxiliary head get a new random initialisation. The torso (embedding, GRU, their LayerNorms) becomes 0.5 x current + 0.5 x new random initialisation. The target network becomes a copy
of the result; AdamW moments and step count go to zero. Replay, temperature and learning-rate schedule go on. **The last reset leaves 397,312 env steps (40 %)**, i.e. 25,088 optimiser steps at U = 128 and 6,272 at
U = 32 (phases 147-244). The training return before collection 147 and at the end is reported, so a missing recovery is visible. It selects nothing.

**Auxiliary.** `tp_loss` of `epa_policies.py`, unchanged, on the 32 trained steps: next observation minus observation, and reward, of the executed action. Total loss = Q loss + `tp_coef` x `tp_loss`.

**Storage.** Observations are stored as integers plus 6 exact floats, as in `epa_translog.py`. The decoded floats must be identical to the originals (unit test and smoke check).

### Why these values

* **Temperature.** The control earns about 10 per episode of about 250 steps, i.e. 0.04 per step, so with gamma 0.97 a typical Q is about 0.04 / 0.03 = 1.3, up to about 4 when rewards are dense. Losing one step
  costs (1 - gamma) x Q, i.e. 0.04 to 0.12; missing a reward costs about 1. If all 16 other actions are worse by 0.04 or 0.12, softmax picks the best one with probability 0.12 or 0.41 at 0.05, and 0.77 or
  1.00 at 0.01. So 0.05 explores among similar actions and still takes an adjacent reward; 0.01 acts on one-step delays. The temperature is constant in the second half, so the final behaviour and the evaluated policy match.
  It is fixed here. No other evaluation temperature is tried.
* **No value transform.** Rewards are about 1 and Q is about 1 to 4. The squared loss estimates a mean; a clipped loss would bias rare rewards towards zero.
* **n = 5** is R2D2's value. Data from old policies biases n-step targets, and nothing corrects this. BBF's decay of n is not used: it would add a schedule tied to the resets.
* **gamma 0.97, not 0.997:** same as the control; TASK-026 found 0.99 (with lambda 0.8) worse for PPO.
* `target_ema`, `batch_seqs`, `learn_start`, `seq_len`, `burn_in` and the reset times are design choices. They are not tuned.

## 4. Stage 1: which configuration

Only the ratio, the resets and the auxiliary vary. The order below is fixed; configurations are dropped **only from the end**.

| id | arm label | U | resets | auxiliary | contrast it adds |
|---|---|---|---|---|---|
| Q1 | `gru256+ln+skip+rq_u128+reset+tp1` | 128 | on | on | full recipe |
| Q2 | `gru256+ln+skip+rq_u32+reset+tp1` | 32 | on | on | ratio, with resets (against Q1) |
| Q3 | `gru256+ln+skip+rq_u128+tp1` | 128 | off | on | resets at the high ratio (against Q1) |
| Q4 | `gru256+ln+skip+rq_u128+reset` | 128 | on | off | auxiliary at the high ratio (against Q1) |
| Q5 | `gru256+ln+skip+rq_u8+tp1` | 8 | off | on | low ratio (against Q3 and Q6) |
| Q6 | `gru256+ln+skip+rq_u32+tp1` | 32 | off | on | resets at the middle ratio (against Q2) |
| Q7 | `gru256+ln+skip+rq_u32+reset` | 32 | on | off | auxiliary at the middle ratio (against Q2) |
| Q8 | `gru256+ln+skip+rq_u32` | 32 | off | off | completes the 2 x 2 at U = 32 |

* **Seeds 7500-7501**, one run per seed. Control **C0** = GRU-TP on the same seeds and lane, with `config` and `arm_kwargs` of
  [C0__s7400.json](../2026-12-23_predictor_ab_oracle_limits/results/E2/C0__s7400.json), run by the unchanged `scripts/run_epa_mini.py`.
* Protocol `EP-A-tuning`, role `tune`, `gate_id` null.
* **Best = highest mean `reward_pct`** over the two seeds, unrounded. Exact tie: higher mean `score_pct`, then lower U, then lower number.
* **Continue only if the best configuration has mean `reward_pct` >= 54.0 and mean `score_pct` > 16.77.** Otherwise stop: NO-GO. If the best one fails the score line, the second best is not used instead.
* Two seeds resolve only large effects. The contrasts are reported with both seeds and are descriptive.

## 5. Stage 2: is it real

* The best configuration, **unchanged**, against C0. **Seeds 7510-7513.** Protocol, role and lane as in stage 1.
* **GO: mean `reward_pct` >= 56.5 and mean `score_pct` > 16.77**, over these 4 seeds only. Stage-1 seeds are not pooled in, because the configuration was selected on them.
* Anything lower is a NO-GO, also a clear gain over C0. The paired difference to C0 is reported either way.

## 6. Final block, only after GO

* **Train seeds 192-201, evaluation seeds 574-583** (`--eval-seed-offset 382`, seed convention `mlflow_v11`). **Single use.** 10 seeds for the configuration and 10 for C0.
* Role `final`, protocol `EP-A`, `gate_id` `G1.2`, clean commit, same lane. No interim look changes anything; all 20 runs are started.
* **Pass rule: mean - 2 SE > 55.49 `reward_pct` and mean - 2 SE > 16.77 `score_pct`** over the 10 seeds of the configuration (SE = sample standard deviation / sqrt(10)). The reference is `MFRL_best`, Dedieu et al. 2025 Table 1. It
  uses the image observation, ours is symbolic; this caveat goes next to every quoted comparison.
* C0 is the same-seed comparison. It does not decide the gate.
* `run_epa_mini.py` cannot write a `gate_id` today. This must be solved before the final block is built.

### Failed runs (all stages)

* A run that fails **before producing an evaluation** (crash, OOM, kernel limit) is re-run **once on the same seed**, and is recorded as a failure (`mlflow_ingest.py --record-failure`) either way.
* A second failure on the same seed: in stage 1 the configuration cannot be selected; in stage 2 the result is NO-GO; in the final block the gate is not passed. No replacement seed.
* A run that finishes with a bad score, also after divergence, is a result. It is not repeated.
* **Means are compared with the lines unrounded.** Every seed is listed.

## 7. Smoke, before stage 1

* **Q1 at 98,304 env steps (24 collections) on development seeds 7590-7592.** Protocol `diag-rq-smoke`, role `diag`. Schedules follow the same fractions (temperature 0.01 from c = 12, lr decay from c = 18). One reset
  after collection 12, so that the reset code runs. It takes 5,120 optimiser steps.
* **Seeds checked on 2026-12-26:** 7500-7501, 7510-7513 and 7590-7592 do not occur as seeds in `docs/core/STATE.yaml`, in a result file name or in a stored seed field. The only hits in the 75xx range are the evaluation
  seed 7572 of one old failure record and its test fixture.
* **Pass:** on each of the three seeds `reward_pct` and `score_pct` are above those of the **uniform-random policy under the same evaluator**, evaluation seed and 256 envs (stored in the row as `random_reward_pct` and
  `random_score_pct`). Also: all values finite, env steps exactly 98,304, optimiser steps and parameter counts as above, observations decoded exactly.
* Beating random is a low bar. It shows that the code learns, not that the method is good. For orientation only: GRU-TP had 19.74 / 3.17 on one other seed at this length.
* **After a failed smoke only defects may be fixed** (code that does not do what this file says), by dated amendment. **At most 3 rounds**, counted in the tuning budget. A hyperparameter is not a defect. After
  the third failure the task stops with "not tested".

## 8. Compute

* **Everything that is compared runs on Kaggle**: private kernels, 2 x T4, one run per GPU, at most two kernels at once, pins of `KAGGLE_COMPUTE.md`. A kernel costs its wall hours once.
* **Why not the PC:** `jobd pc` on 2026-12-26 07:47 JST says "PC half: no GPU, CPU and RAM up to 50%". GPU jobs are refused there, so the smoke runs are on Kaggle too. No training on the VPS.
* **Quota:** 30 h per week, reset 2026-12-26 09:00 JST, next reset 2027-01-02 09:00 JST.
* **Measured:** the control takes about 7 min per run (430-437 s wall, 349-356 s of it training, 7,808 optimiser steps over 64-step sequences); a 100k GRU smoke took 197 s.
* **Estimate for RQ (nothing measured).** The control bounds one step with 8 sequences at 45 ms, because its training time includes rollout and compilation. RQ unrolls 53 steps with two networks and 64 sequences. Assumed:
  60 ms per step, range 40 to 85, plus 5 min for compilation, collection, refresh and evaluation.

| | expected per run | range |
|---|---|---|
| U = 8 | 9 min | 8-10 |
| U = 32 | 20 min | 15-27 |
| U = 128 | 66 min | 46-92 |
| C0 | 7 min | measured |

| session hours (two runs in parallel) | expected | upper end |
|---|---|---|
| stage 1 (16 + 2 runs) | 4.9 | 6.7 |
| stage 2 (4 + 4 runs) | 2.4 | 3.3 |
| final block (10 + 10 runs) | 6.1 | 8.3 |
| **sum, without kernel setup and idle GPUs (allow 10 %)** | **13.5** | **18.2** |

* **Why 128 is the highest ratio:** a run should take at most 90 min on one T4. The next doubling would take about 2 h. **Check after the smoke:** project the 1M time from the measured seconds per optimiser step. If it exceeds 90 min, "128" is
  replaced in Q1, Q3 and Q4 by the largest of 96 and 64 that fits, by amendment **before stage 1**. The smoke scores play no part in this.
* **QUOTA RULE.** The first stage-1 kernel holds Q1 on seeds 7500 and 7501. After it, project stage 1 + stage 2 + final block in session hours, using the measured times and including the hours already used. If this exceeds
  the week's remaining quota, drop configurations from the end of the list (Q8 first) by amendment, **before looking at which configuration is ahead**. Q1-Q3 always stay. If that is still too much, the final block waits for the next
  quota week; seeds, lines and settings do not change.
* **No resumable state (deviation from ADR-002, decided here).** ADR-002 asks for checkpoints every 100k steps and `--resume`. RQ runs do not save one: **a failed run is repeated on the same seed.** Reasons: a run is at most about 90 min, far below ADR-002's 24 h
  limit; a checkpoint would have to hold the replay buffer, both networks, the optimiser and all env states; GPU runs here are not bit-reproducible, so a resumed run is not the same run either; and resume code is one more source of defects. The cost of a
  failure is at most one run. Progress is printed at least every 10 collections.

## 9. L0: lane check (PC only, optional)

TASK-046 left one doubt: its 1:1 oracle was 3.78 lower than the same setting in TASK-041 (other lane, other seeds). L0 runs the oracle horizon-1 1:1 arm (`r1`) and C0 on **seeds 7400-7401 on the PC GPU** and compares
them with the Kaggle values of TASK-046, by the mean difference PC - Kaggle over both seeds.

| arm | Kaggle 7400 | Kaggle 7401 | mean `reward_pct` |
|---|---|---|---|
| r1 (simulator as model: upper-bound control, never a gate) | 51.88 | 49.91 | 50.90 |
| C0 | 48.70 | 48.21 | 48.46 |

* **Difference above 2.0 on the oracle arm with the control within 1.0:** the imagined-update path differs between the lanes. **Otherwise:** a seed effect.
* It runs only when `jobd pc` says `available`. If that does not happen during this task, L0 is reported as "not run".
* **It changes nothing else**: not the E3 verdict, not a line, not a configuration. RQ has no imagined updates.

## 10. Critical review

| check | finding |
|---|---|
| answer leakage | None by design. The input at t is the observation at t and a GRU state built from earlier observations. Rewards and observations after t enter only the training targets. The refresh sweep runs forward in time and is cleared at episode ends. Tests required: Q(t) does not change when later data changes; nothing crosses a `done` |
| oracle at decision or training time (P3) | None. No env state is copied, reset or branched. The true achievement vector is read only by the evaluator. L0's oracle arm is separate and never counts |
| executed transitions only (P4) | Yes. Q targets and `tp_loss` use the action that was executed |
| game knowledge (P5) | None. The reward is the environment's, including the +-0.1 health terms. Disclosed generic choices: gamma, n, temperature. The integer storage follows the observation format and changes no input value |
| seeds (P8) | Development 7590-7592, selection 7500-7501, confirmation 7510-7513, final 192-201 / 574-583. All disjoint; no best seed, no best checkpoint |
| equal effort (P9) | See below. RQ gets fewer tuning runs than GRU-TP had, but **much more compute per run** |
| counted steps (P10) | 999,424 per run, including the 20,480 random steps. No other data. Replayed transitions are not env steps and are reported as U |
| parameters (P11) | All trained modules in `params_total`, also the auxiliary head. The target copy is not trained and is reported separately. With it, RQ with the auxiliary holds 2,001,000 numbers |
| can the test fail? | Yes. Three fixed lines on the real environment (54.0, 56.5, mean - 2 SE > 55.49) and a score line. The expected outcome is a failure |

**Tuning budgets.** RQ: at most 8 configurations x 2 seeds at 1M steps, 4 confirmation runs, at most 9 smoke runs. GRU-TP in earlier tasks: 4 auxiliary weights (TASK-025); 10 one-factor configurations, 22 runs plus 4 reference runs (TASK-026); 14 configurations x 4 seeds without
reward changes, and more with contested ones (TASK-027); before that, about 30 recipe runs of its base network (TASK-024). Every RQ result file states its own budget in `tuning_budget`. C0 is not re-tuned here.

**Claims that would not follow**

* From a pass: "the architecture works", "accuracy without scaling", "the same compute as PPO", or "better than `MFRL_best` on images".
* From RQ above C0: "off-policy learning is better than PPO". Learner, compute, batch size and target rule all differ.
* From a NO-GO: "replay cannot reach G1.2". It covers this learner, these untuned settings and U <= 128.
* From stage 1: "resets help" or "the auxiliary helps", at n = 2.

**Known weak points:** exploration is only softmax noise around Q; 5-step targets on old data are biased; the target takes the maximum while the policy samples; resets lower the training return for some collections.

## 11. Names (parallel tasks rely on them)

| what | name |
|---|---|
| pure functions, no craftax import | `src/pipeline/rq_math.py` |
| learner | `src/pipeline/epa_rq.py`: `RQConfig` (NamedTuple), `RQTrainer` |
| runner, aggregation | `scripts/run_epa_rq.py`, `scripts/aggregate_rq.py` |
| results | `results/{SMOKE,S1,S2,FINAL}/<Q1..Q8\|C0>__s<seed>.json` in this directory |
| job files | `jobs/t047-*.json` in this directory |
| arm labels | `gru256+ln+skip+rq_u<ratio>[+reset][+tp1]` |
| `arm_key` | `rq_gru` |
| tuning runs | protocol `EP-A-tuning`, role `tune` |
| smoke runs | protocol `diag-rq-smoke`, role `diag` |
| final runs | protocol `EP-A`, role `final`, `gate_id` `G1.2` |
| LFS copies | `output/phase1/rq_t047/` |

Result files follow schema v2 (`../RESULT_SCHEMA.md`). They also record U, optimiser steps, trained transitions, `params_target_copy`, the final temperature, and in at most 10 bins: training return, Q loss, auxiliary loss, gradient
norm, mean of the largest Q, policy entropy. Arms go into `MODEL_REGISTRY.yaml` (provisional) and new parameters into `MLFLOW_PARAM_NAMES.yaml` before the first ingest.

## Amendments

### A1, 2026-12-26, before the first smoke run: two more smoke runs and a size probe

* **Added to the smoke kernel:** Q2 (U = 32, resets and auxiliary on, reset after collection 12) and Q5 (U = 8, no resets) on seed 7590, 98,304 env steps each. Reason: the speed of all three ratio levels must
  be measured, and Q1 alone covers only U = 128. For these two, "pass" asks for `reward_pct` above the uniform-random policy and finite values. The rule of section 7 for Q1 on three seeds is unchanged.
* **Added:** `scripts/adhoc/probe_rq_fullsize.py`, which fills the full 999,424-step buffer with uniformly random actions and measures memory, seconds per phase of each level and the refresh sweep. It evaluates nothing.
* **The cap of 9 smoke runs stays.** Round 1 uses 5, so rounds 2 and 3 together may use 4.
* Progress is logged after every collection (`--log-every 1`), to separate compilation from steady state. No setting of the learner changes.
