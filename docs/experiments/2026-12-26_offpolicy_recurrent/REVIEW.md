# Review of the RQ learner before any run (TASK-047 r4, 2026-12-26)

**Verdict: no defect found.** `src/pipeline/rq_math.py` and `src/pipeline/epa_rq.py` (commit `2d7cecc`) do what [README.md](README.md) registers. Neither file was changed. No registered value was changed.

This says that the code matches the registration. It does not say that RQ will learn Craftax-Classic: nothing here trained on it beyond one 16-step check.

* Tests: `tests/test_epa_rq_review.py`, 14 tests. Expected values come from the README and from plain Python/numpy loops, not from the author's tests.
* Check: `python -m unittest tests.test_rq_math tests.test_epa_rq tests.test_epa_rq_review` in the `dpod-cpu-venv` container: 48 tests OK in 354 s.
* "Chain" below is a 5-step memory task that replaces Craftax inside the tests. Collection, sampling, learning, refresh and evaluation are the learner's own code.

## Points

| # | point | verdict | evidence |
|---|---|---|---|
| 1 | n-step double-Q target | correct | 60 random cases (length 1-13, n 1-6, three discounts, done rate 0-0.6) equal a step-by-step loop, including which targets are unusable: `test_against_a_slow_loop` |
| 2 | burn-in, state at episode ends, stored against recomputed state | correct | Q in sampled windows equals Q recomputed from the first step of the stream (error < 1e-5), across episode ends, for stored states and for refreshed states after a parameter change. Without the refresh they differ, as expected. The live acting state after a refresh continues the same stream: `test_windows_continue_the_stream` |
| 3 | auto-reset | correct | With a done at a trained step, replacing all later observations, actions and rewards leaves the loss gradient of the earlier steps unchanged, for Q loss plus auxiliary. Without the done it changes: `test_nothing_of_the_next_episode_is_used` |
| 4 | sampled indices | correct | 64,000 windows of the registered shape: one env, one unbroken time range, never past the filled part, with the GRU state of exactly that window. All valid windows occur, uniformly (chi-square). Nothing is ever overwritten: capacity is the whole run. Never trained over a full run: 2048 transitions, as registered: `TestSampling`, `test_buffer_is_the_executed_stream` |
| 5 | update-to-data ratio, env steps | correct | The real driver with stand-ins for the heavy calls counts 999,424 env steps and 3,840 / 15,360 / 61,440 optimiser steps for U = 8 / 32 / 128. The compiled loop has 2U steps, and the loss counts 2048 trained transitions in one of them: `TestCountsAndOrder` |
| 6 | target update, resets, optimiser, learning rate | correct | Six steps with a reset after the third equal a float64 numpy version of clipping, AdamW and the target EMA (after the step, from the new parameters); after the reset, moments and step count start at zero. Learning rate and temperature equal the README formulas at all 244 collections; the learning rate follows the collection, so the number of optimiser steps cannot shift it. Order of collect, reset, learn, refresh as registered |
| 7 | acting and evaluation rule | correct | With a Q table whose softmax at 0.01 gives 0.20 and 0.05, both collection and the shared evaluator show these frequencies. Greedy or temperature 0.05 would not. No greedy path exists in the code: `test_acting_and_evaluation_draw_from_the_same_softmax` |
| 8 | `params_total`, target copy | correct | Counts by hand from the layer sizes: 1,121,237 / 879,763 / 879,763. The target equals the online network at the start and after a reset, and has no auxiliary head |
| 9 | P3, P4, P5, P10 | no violation | Read in code. The buffer holds observation, action, reward, done, GRU state and the count table, nothing else. `env` state is only passed to `env_step`, one call per counted step, with the sampled action. Q loss and auxiliary use the stored action. The environment reward is stored and used unchanged. The learner contains no game-specific rule. Achievements are read only by the evaluator |
| 10 | learning on a problem with known Q | learns | See below |

### Point 10

The chain shows a cue at step 0 and pays 1 at step 4 for the action that matches it, so the GRU must carry the cue. Data: uniformly random actions.

| setting | known fixed point | largest error over all 170 values |
|---|---|---|
| n = 1, 4 runs of 3200 steps | optimal Q | 0.02-0.03 |
| n = 5, 4 runs of 3200 steps | return of the random behaviour | 0.10-0.13 (0.08 is the sampling noise of the returns themselves, measured on seed 0) |

`train()` with the registered n = 5 and one reset raises the return from below 0.2 to above 1.0 (optimum 1.2).

**One result looked like a bug and was followed up.** With n = 5 the first version of the test stopped with an error of 0.53: the network ignored the cue. Cause: a plateau, not a defect. In 8 learner runs (2 seeds, 2 learning rates, n = 1 and 5) the cue was used only after 600 to 3000 optimiser steps, and then always correctly.
A separate regression on whole episodes, with hand-made targets and without the learner's replay or loss code, has the same plateau: 7 of its 8 runs had not left it after 3200 steps. Only the test was changed (lower learning rate, more steps).

## Can the tests fail?

Eleven defects were put into copies of the code, one at a time. Each made at least one review test fail; the unchanged copy passed.

State not cleared after a done (in the unroll; in the refresh), value taken from the online network, bootstrap across a done, stored state one stride late, window past the filled part, newest window never sampled, auxiliary ignoring a done, optimiser kept across a reset, evaluation at temperature 0.05, target lagging one step.

## Registered sizes on real Craftax

One check with the full network and batch on CPU, seed 7599, not a result: 20,480 random steps decode exactly (109 episode ends), 16 optimiser steps train 32,768 transitions, all values are finite, and both losses fall on a fixed batch (Q 0.042 to 0.039, auxiliary 0.85 to 0.59).

## Defects and fixes

None.

## Doubts about the design (not changed)

1. **n = 5 without correction pulls Q towards the behaviour that made the data.** On the chain with random data Q ends up to 1.07 away from the optimum. The README names this bias. Uniform replay keeps the 20,480 random steps and all early data to the end, so a NO-GO could come from this and would not speak against replay in general.
2. **Learning to use memory can take hundreds to thousands of optimiser steps** (point 10; a toy with another width and learning rate, so the number does not transfer). U = 8 has 3,840 steps in total, and U = 32 has 6,272 after its last reset. A weak result there may mean too few steps.
3. **The auxiliary dominates the early gradient.** In the check above its gradient norm was 0.96 against 0.22 for the Q loss at the start, and 0.25 against 0.13 after 16 steps. Both are far below the clipping limit of 10. Q1 against Q4 and Q2 against Q7 measure its effect.
4. **Wording of README section 3:** "every inner transition lies in exactly two windows" holds except for the first 16 and the last 16 trained steps of each stream, which lie in one (2048 transitions of a full run). No effect on any count.

## Not checked

GPU speed and memory, numerical differences between GPU and CPU, a full-length run, the runner and the aggregation (`scripts/`), and the evaluator itself (shared with the control and unchanged).
