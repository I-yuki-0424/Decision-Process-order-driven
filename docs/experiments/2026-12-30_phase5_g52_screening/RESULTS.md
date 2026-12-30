# Phase 5, G5.2 screening: results

TASK-20261230-052, 2026-12-30. Rules: [README.md](README.md), fixed before any run.

## Main result

**There is no result. None of the 50 comparison runs was started, so the question is still open.** The question was: can a learned check, which decides when to commit to several actions, win back the points lost by committing at random?

| k (actions per commit) | 1. Does the check help? | 2. Is the 2.0-point margin in reach? | 3. Would a gate be worth running? | 4. Share won back |
|---|---|---|---|---|
| 2 | **missing** | **missing** | **missing** | **missing** |
| 4 | **missing** | **missing** | **missing** | **missing** |

* "Missing" is not a label of README.md. In particular it is **not** UNRESOLVED: that label needs 10 pairs of runs. Here n = 0.
* Nothing here speaks for or against a learned check.

## Why the readings are missing

A short test run (the smoke: one seed, 98,304 env steps per arm) had to pass before the 50 runs. Four arms passed, **L4 failed**. Source of all numbers in this section: [SMOKE.md](SMOKE.md).

The arms: P0 decides at every step. R2 and R4 commit by a coin. L2 and L4 commit when the learned check predicts little harm. f is the share of env steps carried out under a commit; the target is 0.52.

| smoke check | R2 | L2 | R4 | L4 |
|---|---|---|---|---|
| training f (R: `train_commit_f_post`, within 0.03; L: `train_thr_f`, within 0.05) | 0.522 | 0.477 | 0.520 | **0.466, fails** |
| f in the evaluation (R within 0.05, L within 0.10) | 0.516 | 0.469 | 0.514 | 0.458 |
| acting work per env step, P0 = 1 (limit 0.90 for k = 2, 0.75 for k = 4; not tested for L in the smoke) | 0.840 | 0.867 | 0.720 | 0.770 |

* L4 missed the limit by 0.004. L2 passed with 0.007 to spare.
* **No code defect is known.** The [review](REVIEW.md) had said before the smoke that L can miss f without one.
* Probable cause, not tested: the acceptance threshold is taken from one rollout and used in the next, while the predicted harm is still rising. Too few commits then pass.
* README.md, section 10 and amendment 1, forbids all 50 runs until an amendment gives a new threshold rule. There is none. So P0, R2, L2 and R4 were not run on their own either ([RUNLOG.md](RUNLOG.md)).

**The smoke scores are not used here.** They come from one seed and about a tenth of the training, and README.md says that they decide nothing.

## Output of report.py

`python3 docs/experiments/2026-12-30_phase5_g52_screening/report.py` prints no table. It stops with exit code 1 (`<repo>` stands for the checkout path):

```
STOP: missing 50 of 50 result files in <repo>/docs/experiments/2026-12-30_phase5_g52_screening/results: L2__s8100.json, L2__s8101.json, L2__s8102.json, L2__s8103.json, L2__s8104.json ...
```

This is the intended behaviour. The script was not changed; `--self-check` of its label rules passes.

## What was asked for, and its state

| item | state |
|---|---|
| labels, every seed, SD and SE, for k = 2 and k = 4 | missing, no runs |
| f, decisions and acting work relative to P0 | missing for full runs; smoke values above |
| evaluation with acceptance 0 | missing, no runs |
| quality of the check (predicted against actual harm) | missing, no runs |
| parameters, total / deployed | P0 1,254,358 / 879,763; R2 and L2 1,368,297 / 993,702; R4 and L4 1,383,785 / 1,009,190 (README.md section 1, equal in the smoke) |
| GPU-hours per run | missing. Projection for all 50 runs: 4.70 session hours of 2 x T4, deliberately on the high side (SMOKE.md) |
| failures | no full run failed, because none was started. One smoke arm failed its rule (L4) |
| detectable effects with the new SDs | missing. The SD of L - P0 and of L - R is still not measured |

## Side effects to keep in mind when the runs exist

From [REVIEW.md](REVIEW.md), section 6. They follow from the design and are not defects.

* **The flag "f not matched" works in one direction only.** If L commits more than R, no label shows it, although L then has the harder task.
* **With f too low, L also does more acting work.** For k = 4 the limit of 0.75 needs f of at least 0.478 (README.md section 3.4).
* R and L learn from fewer decisions than P0: about 74 % (k = 2) and 61 % (k = 4) of its samples.
* Entropy, KL and clip share are joint values over a different number of actions in each arm. They must not be compared between arms.
* L's rank correlation is computed on commits that the check selected. It is not comparable with R's.
* The agents are told which actions a commit executed. The pre-check agents were not.
* In the evaluation with acceptance 0 the agents meet conditions they did not train in. It is a hint, not a clean split between learning and acting.

## What does not follow

* **"A learned check does not help", or "it does".** It was not tested.
* "L4 cannot work." It missed a technical limit on f in a short run. Whether this goes away in a full run is not known.
* "The smoke shows which arm is better." It has one seed and does not decide anything.
* Any new statement about the pre-check losses of 8.91 (k = 2) and 13.48 (k = 4) `reward_pct` ([source](../2026-12-28_phase5_prechecks/RESULTS.md)). They belong to another agent on other seeds and are neither pooled nor paired with this screening.

**These limits also hold for later runs of this design:** it is one check, one label, one f and one budget, on tuning seeds. It is not EP-A and not comparable with papers or block Z. The harm label measures disagreement between two policies, not lost reward. "Less decision work" is not "faster": the batched code computes the network at every tick.

## What is needed next

1. A dated amendment of README.md with a new threshold rule.
2. The code change and an independent review of it.
3. The smoke again on seed 8091, with all checks passing.
4. The 50 runs from one commit, then `report.py` and a new version of this file.

What this means for the proposed lines: [PROPOSAL.md](../2026-12-28_phase5_lines/PROPOSAL.md), section "G5.2 screening (2026-12-30)".

## Departures from README.md

* The 50 registered runs were not made. This follows its own stop rule.
* No label, seed or rule was changed, and nothing post hoc was added.
