# Results: data reuse at an unchanged number of optimiser steps

Runs 2026-12-22 22:18 to 2026-12-23 00:24 JST. Design and decision rule: `README.md` (committed before any result).
**No gate id, not gate evidence**: tuning seeds, role `tune`, protocol `EP-A-tuning`.

## Verdict

RE2 - C0 = **-2.91 +- 0.56 reward_pct** (paired, n = 4). The rule asked for >= +2.0, so **reuse is closed for this
PPO+GRU learner**. RE2 is below C0 on every seed.

## Per seed

| seed | C0 reward | RE2 reward | diff | C0 score | RE2 score | diff | C0 train s | RE2 train s |
|---|---|---|---|---|---|---|---|---|
| 7300 | 51.33 | 48.08 | -3.25 | 22.63 | 20.15 | -2.48 | 2445 | 2565 |
| 7301 | 50.94 | 48.53 | -2.41 | 22.07 | 18.98 | -3.09 | 2329 | 2567 |
| 7302 | 49.61 | 47.94 | -1.67 | 20.83 | 16.43 | -4.41 | 1541 | 2591 |
| 7303 | 50.14 | 45.85 | -4.30 | 20.19 | 15.88 | -4.31 | 1760 | 2855 |
| mean +- SE | 50.51 +- 0.39 | 47.60 +- 0.60 | **-2.91 +- 0.56** | 21.43 +- 0.56 | 17.86 +- 1.02 | -3.57 +- 0.47 | | |

Every run: 999,424 env steps, 256 completed eval episodes, 0 censored, `params_total` 1,254,358, `params_deployed` 879,763.
All eight planned runs finished with rc 0; none failed, was killed or was repeated. RE4 was not run (optional; RE2 already
decides the rule).

## approx_kl and other training diagnostics

`train_diag` has 10 bins over training, each a mean over about 24 updates. Largest bin per run:

| seed | C0 approx_kl max | RE2 approx_kl max | C0 clip_frac max | RE2 clip_frac max |
|---|---|---|---|---|
| 7300 | 0.059 | 0.164 | 0.393 | 0.481 |
| 7301 | 0.065 | 0.312 | 0.399 | 0.469 |
| 7302 | 0.069 | 0.220 | 0.396 | 0.450 |
| 7303 | 0.068 | **1.564** | 0.399 | 0.477 |

* RE2's approx_kl is above C0's in every bin of every seed, mostly 2-3 times, although the number of optimiser steps is the same.
* Seed 7303 had an instability in bins 5-6: approx_kl 1.56 and 0.96, grad_norm 5.1 and 6.3 (about 1 otherwise). It
  recovered and has the lowest reward. No run diverged or became NaN.
* Entropy falls faster in RE2: 0.93-1.12 in bin 4 against 1.46-1.56 for C0.
* For RE2 these are averages over new and old slots, measured against the policy at the start of the update. The two slots are not
  logged separately, so the source of the higher KL is unknown.

## Achievements (mean rate over 4 seeds, %; differences of at least 7 points)

| achievement | C0 | RE2 | diff |
|---|---|---|---|
| make_stone_pickaxe | 36.7 | 10.9 | -25.8 |
| make_stone_sword | 35.3 | 14.3 | -21.0 |
| wake_up | 52.9 | 44.6 | -8.3 |
| place_plant | 96.7 | 89.4 | -7.3 |
| collect_sapling | 97.1 | 90.0 | -7.0 |
| defeat_zombie | 8.7 | 23.0 | +14.4 |

The loss is mostly in the stone tools. eat_plant, diamond and both iron tools stay at 0 in both arms.

## Reading

* The extra optimiser steps of TASK-028 are **not the whole explanation** of its loss: with them removed, reuse at K = 2 still loses
  2.9 points. The TASK-028 figure (-4.3, other seeds, other platform) is not paired with this one, so the gap between the two
  is not an estimate of the step-count effect.
* Not separated here: stale data (policy, GRU start states), twice the passes per sample, and the larger minibatch at an
  unchanged learning rate. The higher KL and faster entropy loss fit "more passes per sample over-update the policy", but
  this test does not prove it.
* Scope: K = 2, this learner (no burn-in, partial off-policy correction), unchanged lr and clip, 1M steps. Off-policy
  learners designed for replay are not covered.
* RE2 also costs more compute: 2x the sequences per optimiser step. The measured train seconds are not a clean comparison,
  because the load on the PC varied between runs.

## Machine and versions

Owner's PC (DESKTOP-4KSITL5, WSL Ubuntu-24.04), **CPU only**, 3 threads per run, three runs at a time, while another task used the GPU.
Python 3.12.3, jax/jaxlib 0.12.1, flax 0.12.12, optax 0.2.9, craftax 1.7.0, numpy 2.5.5. Code: commit `dcf5faa`, clean tree,
`code_sha256` `9a5cf3c69080`, evaluator commit `733a086`. The C0 config is identical to `C0__s7100.json` (compared field by field).
The commit hash is that of the branch before jobd's rebase; the code hash identifies the content.

Check: `python -m unittest tests.test_epa_replay` on the PC (code `da89c6f`, same `src/` and `tests/`): 6 tests OK, 618 s. It
includes a bitwise comparison of the default mode with the TASK-028 constructor.

Not done: MLflow ingest. The store is local to a checkout and these files are outside `output/`. In the checkout in use:
`python scripts/mlflow_ingest.py docs/experiments/2026-12-22_reuse_equal_steps/results`.
