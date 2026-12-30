# Why L commits less than its target share: diagnosis

TASK-20261230-052, 2026-12-30. Sections 1 and 2 were committed before the kernel was pushed.
**These runs take extra env steps for probes. They are a diagnosis, never a result:** no score is computed, nothing goes to `results/`, `output/` or MLflow.

## 1. Definitions

Runs: the OLD rule at smoke size (98,304 counted steps, 24 updates, coin phase 12). L2, L4, R2, R4 on seed 8091; L2, L4 on seed 8093 (evaluation seed would be 8475; no evaluation is made). Commands of `jobs/t052-smoke.json`, job file `jobs/t052-diag.json`. Code: `src/pipeline/epa_commit_diag.py`, `scripts/diag_commit_threshold.py`. Seeds 8093 and 8475 were unused (grep over py, md, yaml, json; 8092 is a dummy seed in `tests/test_run_tooling.py`).

After every update, five thresholds. Each is `quantile_threshold` at p = accept_prob(0.52, k) of the check's predictions **with the parameters after the update**:

| | states | proposals |
|---|---|---|
| A, as registered (= acting theta) | stored | stored |
| B | stored | drawn again from the updated policy and head |
| C | probe rollout, updated parameters, from env states and carry at the START of the rollout just used | its own |
| E | the same from its END: an independent copy of the next rollout | its own |
| O | the next real rollout itself (bookkeeping check) | its own |

C and E act with threshold A and the rule of the next rollout, so they differ only in the start state (and the random key).

* q = share of ALL decisions of the next real rollout (coin decisions included) whose acting-time prediction is below the threshold. f = k q / (k q + 1 - q).
* Pooled over rollouts 13-24 (thresholds computed after updates 12-23): sum of counts / sum of decisions. Spread: SD of the per-rollout q.
* Causes: B - A old proposals; C - B fit of the check to its own data; E - C drift of the states; p - E noise.
* Validity: O's share is p up to rounding; A equals the acting theta. Otherwise the instrumentation is wrong and nothing is read.

## 2. Decision rule (fixed before the run)

For L2 and for L4, q_E is pooled over both seeds and rollouts 13-24.

* **Both f values within 0.02 of 0.52:** the cause is the unfair sample.
* **Otherwise the cause is elsewhere** (acceptance or accounting). Look for a defect in the code and write down whether one was found, with proof. The next tasks do not start.

## 3. Outcome

**The decision rule is met: f from E is 0.529 for L2 and 0.519 for L4 (target 0.52, limit 0.02). The cause is the unfair sample.** The threshold is taken on the same states the check has just been trained on. There its predictions are lower than on fresh states, so the quantile is too low for the next rollout. No defect was found in acceptance or accounting.

Kernel `bfloat16/dpod-t052-diag` (private, 2 x T4), commit `bfeb0065`, clean. Pushed 16:36 JST, first seen running 17:06, complete 17:19. Six of six runs ended. Raw files and logs: `diagnosis/`; every number below: `python3 diagnosis/analyse.py`.

**Instrumentation valid in all six runs:** A equals the acting theta (recomputed by a separate scan, largest difference 2.4e-7); O's count is p x decisions up to rounding (at most 0.5 decision); no threshold decision was accepted against `prediction < theta`. In the unit test, training with and without probes gives bit-identical parameters and old curve columns.

### Share of the next rollout below each threshold, rollouts 13-24 pooled, q / f

| run | p | A | B | C | E | O |
|---|---|---|---|---|---|---|
| L2, 8091 | 0.3514 | 0.3196 / 0.484 | 0.3196 / 0.484 | 0.3495 / 0.518 | 0.3635 / 0.533 | 0.3514 / 0.520 |
| L2, 8093 | 0.3514 | 0.3250 / 0.491 | 0.3239 / 0.489 | 0.3577 / 0.527 | 0.3561 / 0.525 | 0.3514 / 0.520 |
| **L2, both** | 0.3514 | 0.3223 / 0.487 | 0.3218 / 0.487 | 0.3536 / 0.522 | 0.3598 / **0.529** | 0.3514 / 0.520 |
| L4, 8091 | 0.2131 | 0.1770 / 0.462 | 0.1778 / 0.464 | 0.2215 / 0.532 | 0.2123 / 0.519 | 0.2132 / 0.520 |
| L4, 8093 | 0.2131 | 0.1621 / 0.436 | 0.1623 / 0.437 | 0.2229 / 0.534 | 0.2129 / 0.520 | 0.2132 / 0.520 |
| **L4, both** | 0.2131 | 0.1695 / 0.449 | 0.1700 / 0.450 | 0.2222 / 0.533 | 0.2126 / **0.519** | 0.2132 / 0.520 |
| R2, 8091 | 0.3514 | 0.3299 / 0.496 | 0.3310 / 0.497 | 0.3516 / 0.520 | 0.3600 / 0.529 | 0.3514 / 0.520 |
| R4, 8091 | 0.2131 | 0.2090 / 0.514 | 0.2084 / 0.513 | 0.2113 / 0.517 | 0.2183 / 0.528 | 0.2131 / 0.520 |

### The cause split, in q: mean over rollouts +- SE (SD between updates)

| run | B - A, old proposals | C - B, fit to the same data | E - C, drift of states | p - E, noise |
|---|---|---|---|---|
| L2, 8091 | -0.0000 +- 0.0008 (0.003) | +0.029 +- 0.017 (0.060) | +0.014 +- 0.016 (0.054) | -0.013 +- 0.007 (0.023) |
| L2, 8093 | -0.0010 +- 0.0006 (0.002) | +0.034 +- 0.015 (0.051) | -0.003 +- 0.019 (0.064) | -0.005 +- 0.009 (0.030) |
| **L2, both** | -0.0005 +- 0.0005 (0.002) | **+0.031 +- 0.011** (0.055) | +0.006 +- 0.012 (0.058) | -0.009 +- 0.005 (0.027) |
| L4, 8091 | +0.0008 +- 0.0008 (0.003) | +0.040 +- 0.015 (0.050) | -0.010 +- 0.009 (0.032) | +0.001 +- 0.007 (0.023) |
| L4, 8093 | +0.0001 +- 0.0008 (0.003) | +0.059 +- 0.009 (0.032) | -0.010 +- 0.010 (0.033) | -0.001 +- 0.009 (0.032) |
| **L4, both** | +0.0005 +- 0.0006 (0.003) | **+0.050 +- 0.009** (0.042) | -0.010 +- 0.007 (0.032) | -0.000 +- 0.006 (0.027) |
| R2, 8091 | +0.0012 +- 0.0011 (0.004) | +0.021 +- 0.009 (0.032) | +0.008 +- 0.017 (0.058) | -0.009 +- 0.013 (0.043) |
| R4, 8091 | -0.0007 +- 0.0007 (0.003) | +0.003 +- 0.009 (0.030) | +0.007 +- 0.013 (0.044) | -0.005 +- 0.006 (0.021) |

* The whole gap p - A (L2 +0.027, L4 +0.040) is in C - B. Old proposals do not matter. A drift of the states is not visible.
* C - B replaces the stored states by fresh ones from the same start. It cannot say which part of the network fits the stored states (the check itself, or the recurrent state and embedding it reads).
* In R the coin acts, so f of R is right whatever theta does. Its check shows the same bias at k = 2 (one seed, about 2 SE), and none that can be told from 0 at k = 4. Why L4 has more than R4 is not measured.
* The SE treats rollouts as independent, with 12 rollouts per run and few seeds. L4 is clear (almost 6 SE), L2 less so (almost 3 SE).

### Against the smoke

L4 on seed 8091: `train_thr_f` 0.4638, smoke 0.4656. Difference 0.002, inside the 0.01 that would need a reason. L2 on 8091: 0.4851, smoke 0.4774 (0.008). GPU runs are not bit-reproducible. On seed 8093: L2 0.491, L4 0.437, so L4 misses there by more than in the smoke.

## 4. Correction of SMOKE.md

SMOKE.md says theta is late: taken in one rollout and used in the next while the predicted harm rises. **That is wrong.** `_update` computes theta with the parameters after the update, and exactly these act in the next rollout, so there is no parameter lag. E uses the same parameters as A and hits the target. The evaluation, where theta and parameters also belong together, missed just as much (0.469, 0.458). The rising threshold curve is real but is not the cause.

## 5. The planned feedback rule

Rule: from update 2 on, a <- clip(a + 0.25 (p - b), p/2, 2p), b = share of the last rollout's decisions below the theta in force, theta = quantile at level a. **Nothing measured shows that it cannot work.**

| run | level that would have given p, as a multiple of p: median (range) | f, level p | f, rule replayed | levels used / p |
|---|---|---|---|---|
| L2, 8091 | 1.08 (0.70-1.38) | 0.484 | 0.524 | 1.00-1.18 |
| L2, 8093 | 1.09 (0.76-1.28) | 0.491 | 0.521 | 1.03-1.14 |
| L4, 8091 | 1.13 (0.82-1.58) | 0.462 | 0.518 | 1.07-1.27 |
| L4, 8093 | 1.25 (0.83-1.61) | 0.436 | 0.494 | 0.97-1.26 |
| R2, 8091 | 1.04 (0.82-1.32) | 0.496 | 0.528 | 1.04-1.14 |
| R4, 8091 | 0.99 (0.78-1.41) | 0.514 | 0.538 | 0.97-1.15 |

* The level needed was inside [p/2, 2p] in all 72 rollouts.
* The replay is open loop: it applies the rule to the recorded rollouts, which do not react to the other threshold. It is an indication, not a test.
* Known limits: the rule corrects the mean, not the scatter between rollouts (SD of q about 0.05 for A). L4 on 8093 was still 0.026 low in the replay, inside the smoke limit of 0.05. The evaluation share was not measured here.
