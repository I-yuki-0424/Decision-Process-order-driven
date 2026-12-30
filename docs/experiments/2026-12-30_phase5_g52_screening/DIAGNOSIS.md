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
