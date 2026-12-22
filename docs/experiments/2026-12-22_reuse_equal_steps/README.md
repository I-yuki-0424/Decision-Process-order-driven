# Data reuse at an unchanged number of optimiser steps (pre-registration, 2026-12-22)

Task c2 of "Phase 1 recovery (rev. 3)". Written and committed before any result of these runs existed.
**No gate id. Nothing here is gate evidence** (tuning seeds, PC CPU).

## Question

TASK-028 (`docs/experiments/2026-10-25_data_scaling_reuse/RESULTS.md`, Q4) trained GRU-TP on the last K rollouts and lost
4.3 reward_pct at K = 2. Its minibatch size was fixed, so K rollouts also meant K times more optimiser steps. The two
effects cannot be separated there. This test keeps the optimiser steps of plain PPO and only enlarges the minibatches:

| arm | rollouts per update | minibatches per epoch | env sequences per minibatch | optimiser steps per update |
|---|---|---|---|---|
| C0 | 1 | 8 | 8 | 32 |
| RP2 (TASK-028, not rerun) | 2 | 16 | 8 | 64 |
| RE2 | 2 | 8 | 16 | 32 |
| RE4 (optional) | 4 | 8 | 32 | 32 |

## Critical review (before running)

* **Not a step-count-free gain.** Each sample still gets 4K passes (RE2: 8) instead of 4, and half of them (for K = 2) use
  stale data: a rollout collected by the previous policy, restarted from the GRU state stored at collection. The forward and
  backward work per update is K times that of C0. A gain would therefore come from **extra compute**, not from
  parameters or extra env steps. It would have to be reported that way.
* **Prior evidence is against it.** Plain PPO with 8 epochs (8 passes, no stale data) gave 41.18 against 48.83
  (TASK-026). The confounded replay gave -4.3 (TASK-028). Both also doubled the optimiser steps, so neither decides this question.
* **What changes besides reuse.** The minibatch is K times larger at an unchanged learning rate, so the gradient noise is
  lower. A gain would not separate "more data per step" from "larger batch through stale data". For the decision below
  that does not matter; a follow-up would need that control.
* **Known approximations, kept from TASK-028:** no burn-in for stored GRU states, and the V-trace weight corrects the leading
  TD term only, so old-slot policy gradients are only partly corrected. The first update fills both slots with the same rollout.
* **No leakage.** The buffer holds only transitions the agent executed. No simulator access, no game knowledge, no
  uncounted env steps.
* **Power.** Four seeds. In TASK-028 the paired SE at n = 4 was about 0.6, so +2.0 is resolvable if the spread is similar.

## Arms and settings

* **C0**: GRU-TP control, `Base_O02_D04_S00`, plain PPO.
* **RE2**: C0 plus `--replay-k 2 --replay-equal-steps`, `Base_O02_D08_S02` (provisional).
* **RE4** (`--replay-k 4 --replay-equal-steps`, `Base_O02_D08_S03`): only if time remains, seeds 7300-7301, descriptive only.
* Config and `arm_kwargs` copied from `docs/experiments/2026-11-25_dyna_g12/results/S1/C0__s7100.json`: `ppo_gru` with ln, skip,
  tp_coef 1.0; 64 envs x 64 steps, 4 epochs, 8 minibatches, lr 1e-3 (linear anneal, warmup 0.05), gamma 0.97,
  lambda 0.625, clip 0.2, ent 0.01, vf 1.0, max_grad_norm 0.5, value_norm 0.99, adv_norm batch, 1,000,000 steps
  (999,424 executed), 256 eval envs.
* Tuning seeds 7300-7303, not used before. Protocol `EP-A-tuning`, role `tune`.

## Decision rule

Metric: `reward_pct` of the final parameters, paired by seed, RE2 - C0 over 7300-7303.

* mean >= +2.0: a lead worth a follow-up.
* otherwise: reuse is closed for this PPO+GRU learner.

`score_pct` and `train_diag` (approx_kl, clip_frac, grad_norm) are reported but do not enter the rule. A failed, killed or
NaN run is recorded as failed and never dropped or silently replaced.

## Execution

Owner's PC, CPU only, through `scripts/pc/dpod_pc.sh`: 3 threads per job. The GPU is used by another task,
whose reservation leaves room for three such jobs, so the eight runs are chained in three jobs (one process and one file per run). Command per run, `$X` = the arm flags:

```bash
python scripts/run_epa_mini.py --arm ppo_gru --arm-kwargs '{"ln": true, "skip": true, "tp_coef": 1.0}' --role tune \
  --protocol EP-A-tuning --steps 1000000 --num-envs 64 --num-steps 64 --epochs 4 --minibatches 8 --lr 1e-3 --gamma 0.97 \
  --lam 0.625 --clip 0.2 --ent 0.01 --vf 1.0 --max-grad-norm 0.5 --value-norm 0.99 --adv-norm batch --warmup 0.05 \
  --eval-envs 256 --tuning-budget "c2 reuse at equal optimiser steps: 2 arms x 4 tuning seeds, no selection" \
  --seeds $S --out /root/dpod/out/reuse_eq/${ARM}__s$S.json $X
```
