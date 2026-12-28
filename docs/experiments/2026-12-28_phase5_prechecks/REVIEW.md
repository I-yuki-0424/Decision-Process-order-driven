# Independent review of the Phase 5 pre-check code

2026-12-28, code at `5b7148b`, before any GPU run. Compared with [README.md](README.md). The reviewer did not write the code.

## Verdicts

| arm | verdict |
|---|---|
| P0 (control) | **GO** |
| P1 (true success of every action) | **GO** |
| P2 (commits of 2) | **GO** |
| P4 (commits of 4) | **GO** |

No defect was found. No code was changed, and README.md needs no amendment. GO covers the code only; the smoke run still has to pass. Section 5 lists side effects that the report must state.

## How it was checked

The code was read against each section of README.md. The two mechanisms were then written a second time from the text, as plain loops over envs and ticks, and compared with the trainers. All of this ran on the CPU with the real environment and the registered network size. Rollouts were small (16 envs x 12, 16 or 32 ticks) and seeds were outside every registered range. The authors' tests were read, not repeated.

**Not checked:** the GPU, a Kaggle kernel, the MLflow ingest, and learning over a full run.

## 1. P0

| point | how | finding |
|---|---|---|
| learner equals block Z | `git diff f9158af4` | `epa_policies.py` and the environment adapter are unchanged. `epa_harness.py` differs only in `make_record`: `phase` is now an argument |
| same result | the runner of `f9158af4` and the present one, same seed, 1,024 steps, 8 evaluation episodes | final parameters bit-identical; scores, curves and diagnostics equal |

## 2. P1

Start states were set by hand to cover sleep, counts at 9, death by hunger, the step limit, natural recovery, the map edge, and useful blocks in front.

| point | how | finding |
|---|---|---|
| key of the branch | craftax source; branch of the executed action against the real `step` | the first half of `split(key)` in both. All 188 real steps that did not end an episode gave the same state in every field |
| label | own label for 17 actions x 192 states = 3,264 branches | 0 differences, including 68 branches that end the episode |
| asleep | 24 sleeping states | adjustment 0; all 17 labels equal |
| acting | own logits, sampling and `logp` | same actions; `logp` within 6e-7 |
| loss uses the stored bits | loss at unchanged parameters, then with the bits flipped | KL and clip share exactly 0, then KL 3.39 |
| critic and transition head see no bits | same flip | value loss and transition loss unchanged |
| direction of learning | expected policy gradient when success is good | raises the scale of all 11 adjusted actions; exactly 0 for the 6 masked ones |
| scale can grow | registered optimiser and schedule, constant gradient | `tanh` reaches 0.5 after about 335-345 steps (43,000-44,000 env steps), also with the gradient clip active. With a gradient of 1e-5, the size of Adam's epsilon, about 1,320 steps (169,000) |
| hand-written success table | read | not imported or used |
| counts | arithmetic and runner | 244 updates, 999,424 env steps, 16,990,208 auxiliary steps; `branch_match` 1.0; `eval_branch_steps` as defined |

## 3. P2 and P4

Three consecutive rollouts per arm, with episode ends placed inside them and a non-trivial value-normalisation state.

| point | how | finding |
|---|---|---|
| acting | own version of sections 5.1 and 5.2 | every action, reward and episode end equal over all three rollouts. So pending actions and h cross the boundary correctly |
| coin and proposals independent | 204,800 draws, pairwise chi-square | no dependence seen; acceptance 0.2006 for p = 0.2 |
| which decisions count, n, R, D, GAE | own backward loop with commits cut by death and across the boundary | same decisions; advantage, return target and old value within 3e-6 |
| joint log-probability | own sum over executed actions | within 1e-6; KL and clip share exactly 0 before the first optimiser step |
| all loss terms | own policy, value, entropy and transition terms | equal to 5 decimals |
| masked means | changed the unexecuted actions and the targets of left-out decisions | loss unchanged |
| evaluator | own loop over the full first episodes of 16 envs | same `reward_pct` and mean length in env steps. Same decisions, ticks and `commit_f` (2,104 / 2,806 / 0.501 for k = 2; 1,833 / 2,939 / 0.503 for k = 4), so only live ticks are counted |
| achievement on the ending tick | read | not visible, as registered, the same in all arms |
| multiply-adds | own arithmetic | 872,960; 942,976; 965,760. The ratio follows from the counted decisions |

## 4. Runner, jobs, registry

| point | finding |
|---|---|
| records of tiny runs of all four arms | `validate()` reports nothing missing. Phase 5, no gate id, `gate_eligible` false. Arm names, protocols and parameter counts as in section 1 of README.md; the per-seed fields of section 9 are present |
| shared initial parameters | equal in all four arms |
| guards | refused: P1 without `oracle` in the protocol or with role `final`; commits with role `final`; both with a gate id, Dyna, replay, `--eval-at`, `--rew-small` other than 1, another base arm, or each other. 12 cases were tried, most of them on the commit flags; the shared condition covers P1 too |
| job commands | compared with `Z2__s192` by a separate parser. P0 differs only in seed, phase, role, protocol, gate id and budget text. P1, P2 and P4 add only their own flag. The smoke jobs also change `--steps` |
| pairs | 40 distinct (arm, seed) pairs, seeds 8000-8009, ordered by seed. `make_jobs.py` reproduces the three files exactly |
| registry | the three new arm names match the records; P1 gets the `oracle_control` tag from its name |

## 5. Does each arm still answer its question?

Yes, within the limits of section 8 of README.md. These differences from P0 follow from the registered mechanisms, but README.md does not spell them out. **They belong in the report.**

**P1**

* **The bits also move the scores of moves, sleep and no-op, relative to the others.** When nothing works, all 11 adjusted actions drop together, so moving becomes up to e^3 = 20 times more likely against them. In a step with natural recovery all 11 rise together. A gain can therefore come from "nothing works here, walk on", not only from choosing the right action. The gap between a failing action and a move is at most 3, not 6.
* The 17 scales share the gradient clip with the policy. In one batch at the start their gradient norm was 0.98 of 5.19 in total, so the other parameters' clipped gradient shrinks by about 2 %.
* Entropy, KL and clip share are those of the adjusted scores.

**P2 and P4**

* **Fewer training samples in every loss, not only the policy loss.** The value and transition-prediction losses also see decisions only, about 75 % and 62.5 % of P0's samples per minibatch. The number of optimiser steps is the same.
* **lambda and the GRU run on decisions.** The advantage looks further ahead in env steps than P0's, and h is updated less often.
* The entropy bonus is a sum over the executed actions, on average 1.33 (k = 2) and 1.6 (k = 4) per decision. The recorded entropy, KL and clip share are joint values and **must not be compared directly with P0's**.
* The new head shares the gradient clip. Its gradient norm was 0.65 of 17.1 (k = 2) and 0.97 of 16.3 (k = 4) in one batch, with enlarged output weights; the effect is below 1 %.

**Weak-control flag (4.4):** the bin that ends nearest 500,000 env steps is the fifth of ten; it ends at 507,904. The stored curve is `B x tanh(g x s)`, so divide by 3 before comparing with 0.5.
