# Independent review of the G5.2 screening code

2026-12-30, code at `b5f17d8`, before any GPU run. Compared with [README.md](README.md). The reviewer did not write the code.

## Verdicts

| item | verdict |
|---|---|
| P0 (control) | **GO** |
| R2 (commits of 2, coin) | **GO** |
| L2 (commits of 2, learned check) | **GO** |
| R4 (commits of 4, coin) | **GO** |
| L4 (commits of 4, learned check) | **GO** |
| `report.py` | **GO** |

No defect was found. No code was changed, and README.md needs no amendment. GO covers the code only; the smoke run still has to pass.

**The main open risk is not a defect: L may miss its share of committed steps** (section 6). The smoke must decide this.

## How it was checked

The review covers `src/pipeline/epa_commit_check.py` and `tests/test_epa_commit_check.py` (README section 8). The review task named `epa_commit.py` and `test_epa_commit.py`; those belong to the pre-check and are unchanged.

The code was read against each section. Network, acting, label, advantage, loss, clip with Adam, threshold and evaluation were then written a second time from the text, as plain loops over envs and ticks, and compared with the trainer. This ran on the CPU with the real environment and the registered network size.

* **Training:** four consecutive updates for each of R2, L2, R4, L4, with 16 envs x 24 ticks, one epoch and one minibatch. Weights were enlarged so that no part was trivial. 16 to 19 episode ends per arm were placed inside the rollouts. The coin phase was 1 update and L's coin share 0.3, to get both kinds of decision in a small sample. The registered 12 updates, 0.10 and 4 x 8 minibatches were checked separately at 64 x 64.
* **Evaluation:** the full first episodes of 16 envs per arm.
* Seeds 9311-9342 and 9399, and offsets of them; none is a registered seed.

The authors' tests were read in part and not run, because no code was changed.

## 1. P0 and the pre-check arms

| point | how checked | finding |
|---|---|---|
| code unchanged | `git diff 1d02ebe` | `epa_harness.py`, `epa_policies.py`, `epa_commit.py` and the environment adapter are identical. In `src/` only `epa_commit_check.py` is new |
| P0, P2, P4 behave as before | runner of `1d02ebe` and the present one, 2,048 steps, 8 evaluation episodes | final parameters bit-identical; records equal except times and provenance |

## 2. Acting, told input, label

| point | how checked | finding |
|---|---|---|
| R and L are one agent | initial parameters compared; code read | all equal. P0's part and the head equal those of P0 and the pre-check; `told` starts at zero. Both compute label, check loss and threshold. They differ in who accepts, and in the counted actions and the inclusion that follow from it |
| who accepts | own version of 3.3 | every decision, its kind, action, reward and episode end equal over four rollouts per arm (observations within 5e-6, from rounding) |
| coin phase and share | trainer at 64 x 64 | L: share of coin decisions 1.0 in updates 1 and 12, 0.103 in updates 13 and 244. R: always 1.0 |
| coin independent | 200,000 keys | coin, kind of decision and proposals: largest correlation 0.004 |
| no observation from inside a commit | own version cannot read it | same actions, h and predictions |
| shadow state never acts | own version keeps it apart; code read | same carried state. The code drops the shadow at the end of a rollout |
| told | own bookkeeping | equal at every decision and over the rollout boundary. None after a rejection, an episode end and at the start. The loss uses the stored value |
| label | own sum KL(look, head) in double precision, natural log, parameters of the rollout | same commits have a label; values within 5e-6. None for cut, crossing or rejected ones. A commit whose last action ends the episode has one |
| simulator | read | one `env_step` per tick, no branching; `env_steps_auxiliary` 0 |

## 3. Learning

| point | how checked | finding |
|---|---|---|
| counted actions, inclusion, advantage | own backward loop per env | same decisions and counts; advantage, return target and old value within 6e-6 |
| ratio and entropy | own sums by the rule of 5.1 | log-probability within 4e-6; KL exactly 0 at unchanged parameters |
| whole loss and gradient | own loss, differentiated | loss terms within 3e-7 (relative); gradients within 3e-8 of the group norm |
| check's loss changes nothing else | gradient of the whole loss with and without it | gradient of `pi` **bit-identical** |
| gradient clip and optimiser | own clip and Adam for each group, four steps | new parameters within 2e-7. `chk` has its own clip and Adam |
| 4 epochs x 8 minibatches | plain index loops at 64 x 64, one update | within 2e-7 |
| threshold | own forward pass with the new parameters, own quantile | within 4e-7; 0.21326 of the decisions lie below it for p = 0.21311 |
| final threshold | `train` with a made-up curve of 244 updates | mean of the last 10; the evaluation does not change it |
| training statistics | own counts | equal |

## 4. Evaluation

| point | how checked | finding |
|---|---|---|
| scores, length, decisions, `commit_f` | own loop, both evaluations, all four arms | equal |
| no coin in L's evaluation | same | equal to a loop without a coin |
| harm statistics | same | same commits and means. Rank correlation equal to 5e-5; that difference comes from rounding in near ties |
| second evaluation | own loop; P0's evaluator on the same `pi` | `commit_f` 0. **Equal to P0's evaluator in every score**, so seed and keys are the same |
| first evaluation not altered | repeated after the second one | same |
| multiply-adds | own arithmetic | 986,688 and 1,020,352 per decision, check and told input included. At f = 0.52: 0.836 (limit 0.90) and 0.713 (limit 0.75) |

## 5. Runner, jobs, report

| point | how checked | finding |
|---|---|---|
| records | tiny runs of the four arms | `validate()` reports nothing missing. Names, parameter counts, `config` keys and per-seed fields as in the README; no gate id |
| refusals | 13 commands | all refused, with the right message |
| job files | own parser against `Z2__s192` | P0 differs in seed, phase, role, protocol, gate id and budget text. The others add only the five commit flags. The smoke also changes `--steps`. 50 distinct pairs, seeds 8100-8109, in the registered order. `make_jobs.py` reproduces the three files exactly |
| label rules | own version of section 2, 200,000 random cases with all label combinations | no difference, signs and f flag included |
| tables | made-up files for 50 runs in a scratch directory; T5 to T10 read | differences, SE, share won back and size flag right |
| defective files | 8 cases | missing file, wrong gate id, steps, commit, arm, seed or second evaluation: stops with a message. A reward of NaN: stops with a traceback, no table |

Two limits of `report.py`, neither changes a label:

* It does not read `config`, so it would not notice another target share. The job files and the single commit cover this.
* It stops on any other file in `results/`. The pre-check kept `params_SHA256SUMS` there; **store it elsewhere this time.**

## 6. Does each arm still answer its question?

Yes, within section 9 of README.md. The points below follow from the registered design. **They belong in the report.**

**Share of committed steps in L**

* The threshold fits the last training rollout, not the next one, and not the evaluation, which has first episodes only. In a 4-update run L's evaluation `commit_f` was 0.36 (k = 2) and 0.28 (k = 4); R's was 0.54 and 0.52. At 64 x 64 the rollout after one update gave 0.46 for k = 4. In the comparison runs the accepted share of threshold decisions was 0.37-0.40 for k = 2 (target 0.35) and 0.08-0.19 for k = 4 (target 0.21).
* These are untrained agents, so this does not predict the full runs. It shows that L can miss f **without a defect**. README section 10 then asks for an amendment of the rule before the 50 runs.
* **The flag "f not matched" works in one direction only.** If L commits more than R, no label shows it, although L then has the harder task. TOO SMALL and OUTSIDE must be read with the printed difference in f.
* With f below target L also does more acting work: 0.93 and 0.92 in those runs, above both limits.

**Numbers that must not be compared between arms**

* Entropy, KL and clip share are joint values over the counted actions. L counts more actions than R from update 13 on, so its curves jump there. P0 counts one.
* The predicted harm and the threshold belong to one agent's own head. A lower harm in L can come from a better head on the moments it selects.
* L's rank correlation is computed on selected commits (README section 6).

**What the arms share, and P0 does not**

* Every loss sees decisions only: about 74 % (k = 2) and 61 % (k = 4) of P0's samples, with the same number of optimiser steps. L loses a few more at the rollout end: 3.9 % against 1.0 % of the decisions in one rollout for k = 4.
* lambda and the GRU run on decisions, so the advantage looks further ahead in env steps than P0's.
* Head and `told` share the gradient clip with P0's parameters; the check does not.
* `told` also tells the agent that k ticks have passed. A difference from the pre-check arms is not due to one of these two alone, and f differs too.

**Second evaluation:** with every proposal rejected, `told` is always none and the GRU is updated at every tick. In training R and L saw a mix. So this diagnostic also contains a change of conditions, not only "what was learned".

## 7. Not checked

* The GPU, a Kaggle kernel and its time, and the MLflow ingest.
* Learning over a full run: whether the check learns to predict harm, and whether f settles at 0.52.
* The seed check of README section 2 was not repeated.
* The own version calls the same `craftax` environment and the same JAX random functions, so an error in those would not show.

# Review of amendment 2 (2026-12-30, before the second smoke)

Only the diff `a751af5..590f0e3` (`src`, `scripts`, `tests`, README.md, `report.py`) against amendment 2. The reviewer wrote neither the rule nor the code. The rest was reviewed above and is not repeated.

| item | verdict |
|---|---|
| P0, R2, L2, R4, L4 | **GO** for each |
| `report.py` | **GO** |

**No defect was found and no code was changed.** GO covers the code only; the second smoke still has to pass.

Runs: real Craftax, CPU, GRU width 16, 16 envs x 24 ticks, 2 epochs x 2 minibatches, 10 updates, coin phase 4, coin share 0.3, seed 9401. `train` and evaluation: 50 updates of 8 x 8, registered coin settings, seeds 9402-9404. "Old" is `src/` of `a751af5`.

| point | how checked | finding |
|---|---|---|
| level a, share b | own plain-Python loops over ticks and envs, L2 and L4, 10 updates each: predictions recomputed with the acting parameters, b over all decisions | a equal within 7e-8 in every update; a = p after update 1; b counts the coin phase and coin decisions |
| bounds | the real update, 16 more per arm, with theta set to +9, then -9 | a stops at exactly p / 2 and 2 p; same agreement |
| theta | own sort at level a over predictions recomputed with the new parameters | equal within 4e-9 in all 52 updates |
| theta in force | 8,065 threshold decisions | each accepted if and only if the acting-time prediction is below it |
| R2, R4 old against new | 10 updates, and `train` over 50 | parameters, Adam, env, carry, key, whole rollouts and the 21 other old curve columns **bit-identical**; only theta differs, from update 2 on |
| L2, L4 old against new | same | bit-identical through the coin phase (4 updates; 12 in the longer run). Coins of the first tick equal in all 10 rollouts, so the random stream is the same afterwards too |
| P0 | `git diff` | no change in `epa_harness.py`, `epa_policies.py`, `epa_commit.py`, `src/environment`, `run_epa_mini.py` |
| evaluation | `train` over 50 updates; old and new evaluator on the same parameters | frozen theta = mean of the last 2 (4 % of 50). Results identical, parameters unchanged by it. Theta and a are written in the training update only, so no evaluation episode enters |
| new fields | `train_fields` old against new | `chk_level_curve` and `chk_level` added, none removed. The level is column 22; columns 0-21 keep their index |
| `report.py` | `git diff` | one line: `SMOKE2` is skipped besides `SMOKE` |
| limits, labels, seeds, target | `git diff` | none changed. `make_jobs.py`, the smoke and 50-run job files, `result_schema.py` and the registry have no diff; README.md only gains lines |
| authors' tests | `TestLevel` and `test_epa_commit_diag` run; the other changed tests read | 7 pass. The others only take the new column and fields |
| diagnosis code | read | a subclass in its own file, used by its own script; no arm imports it |

**Numbers.** `diagnosis/analyse.py` was run again. The f values 0.487, 0.529, 0.449, 0.519, the gaps +0.031 +- 0.011 and +0.050 +- 0.009, and "0.026 low" for L4 on seed 8093 agree with it and with DIAGNOSIS.md. The four bounds are right.

**Honesty about the limit: yes.** The amendment says that training f is now fed back, that its check is therefore weak evidence, and that evaluation f is not fed back and is the independent evidence. It also says that the replay is open loop and that the scatter stays.

**To keep in mind, none of it a defect**

* The evaluation theta is taken at the corrected level, so it carries over the correction learned on training rollouts. Whether that fits first episodes is open; only evaluation f shows it.
* The result file's `config` does not hold gain and bounds; the commit identifies them. `report.py` neither requires nor prints the new fields, as the amendment says.
* `planned` in a rollout can differ between old and new at ticks that are not decisions. It is read at decisions only.

**Not checked:** the GPU, the registered network size, whether a full run settles at 0.52, and that "no other value was tried" (only the stored replay, with gain 0.25 and 0, can be seen).
