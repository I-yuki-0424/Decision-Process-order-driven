# Phase 1 close-out: final gate block Z and the E1 extension (pre-registration, written before any result)

Task: TASK-20261226-048. Written 2026-12-26, before any run of this task. After the merge the text above "Amendments" is not edited; later changes are dated amendments.

**Questions**

1. What do the five fixed Phase-1 configurations score on ten seeds that no run has used, all on one lane? (block Z)
2. Do the predictor verdicts of TASK-046 (2 seeds) hold on 4 seeds? (E1 extension)

**What this is not.** It is not a search: no configuration is new, nothing is tuned, nothing is selected. It is the last Phase-1 block. A gain or loss against earlier blocks is not a finding.

**Expectation, stated in advance: G1.2 FAIL.** The best clean block so far is 49.61 +- 0.55 `reward_pct` (Z3, TASK-027). The line is 55.49.

Metrics are `reward_pct` / `score_pct` as defined in `../../core/MASTER_GUIDANCE.xml`. SE = sample standard deviation / sqrt(n).

## 1. Block Z

**Train seeds 192-201, evaluation seeds 574-583** (`--eval-seed-offset 382`, seed convention `mlflow_v11`). **Single use.** 5 arms x 10 seeds = 50 runs, one run per seed and arm.

* Role `final`, protocol `EP-A`, `--steps 1000000`, i.e. exactly **999,424 = 244 x 4096** executed env steps. Craftax-Classic symbolic 1345-d, default episode length, environment reward unchanged.
* Sampled policy, first episode of 256 fresh envs per seed, final parameters only. The parameters are saved (`--save-params params`).
* Runner: `scripts/run_epa_mini.py`. No Dyna, no replay, no intermediate evaluation, no `rs0`.

| id | arm | config and `arm_kwargs` copied from | `params_total` | gate |
|---|---|---|---|---|
| Z0 | `gru256` | `output/phase1/final_1000k_t020/ppo_gru__s42.json` | 875,538 | none |
| Z1 | `gru256+ln+skip` | `output/phase1/push_t025/finalH/G4__s152.json` | 1,012,884 | G1.0 |
| Z2 | `gru256+ln+skip+tp1` (GRU-TP) | [G4TP1__s172.json](../2026-10-22_sample_efficiency/results/finalJ/G4TP1__s172.json) | 1,254,358 | G1.1 |
| Z3 | `gru256+ln+skip+tp1+lp1k3` | [G_lp1__s172.json](../2026-10-22_sample_efficiency/results/finalJ/G_lp1__s172.json) | 1,521,622 | G1.2 |
| Z4 | `tfgru64x2w128+mem+pa+hs+tp1h` | `output/phase1/push_t025/finalI/TP1h__s162.json` | 484,117 | none |

`params_total` is the value of the stored file. A run with another count is a defect. Each source is one file of the arm's last pre-registered block; all ten files of that block have the same config.

| setting | Z0 | Z1, Z2, Z3 | Z4 |
|---|---|---|---|
| envs x steps, epochs x minibatches | 64 x 64, 4 x 4 | 64 x 64, 4 x 8 | 64 x 64, **3** x 8 |
| learning rate (linear to 0), warm-up | 0.001421..., none | 1e-3, 5 % | as Z1 |
| gamma, lambda | 0.995, 0.8 | 0.97, 0.625 | as Z1 |
| entropy, value coefficient, gradient clip | 0.003, 0.5, 1.0 | 0.01, 1.0, 0.5 | as Z1 |
| value normalisation, advantage normalisation | off, per minibatch | 0.99, per batch | as Z1 |

* **Z0 is "the recipe before the shared recipe", not "untuned".** Its settings came from a random search of 16 trials x 2 tuning seeds (TASK-020). Z1 differs from Z0 in the network **and** in the recipe, so Z1 - Z0 does not
  show the effect of either.
* **Keys missing in old files.** The runner gained options after some files were written. Each missing key is passed explicitly with the value that switches it off: `value_norm` 0, `adv_norm` minibatch, `warmup` 0, `remat` off,
  `ent_final` -1, `lr_sched` linear, `rew_small` 1 (`lr_knee`, `lr_knee_frac` have no effect then). Checked by reading the difference between the Z0 commit `aa66385e` and today's `epa_harness.py`: with these values the
  learner's formulas are the old ones.
* `anneal_lr` has no flag. It is true in every source file and in the default.
* `make_jobs.py` reads the source files, parses every command back with the runner's own flags and defaults, and stops unless the result equals the stored config.

### Gates

| gate | arm | rule on the 10 seeds, both metrics | reference (Dedieu et al. 2025, Table 1) |
|---|---|---|---|
| G1.0 | Z1 | mean >= 42.7 and mean >= 9.6 | 0.9 x `MFRL_4M_reimpl` |
| G1.1 | Z2 | mean - 2 SE > 47.40 and mean - 2 SE > 10.71, `params_total` <= 4.0M | `MFRL_4M_reimpl` |
| G1.2 | Z3 | mean - 2 SE > 55.49 and mean - 2 SE > 16.77 | `MFRL_best` |

* Values are compared unrounded. Every seed is listed.
* **Each gate is read on its own arm only.** If another arm happens to be better, that passes no gate.
* The references use the image observation, ours is symbolic. This caveat goes next to every quoted comparison.
* **This is not the first look at G1.1.** Z2 ran in eight earlier 10-seed blocks. Whether an earlier pass counts is an open owner decision ([ADR-003](../../DECISIONS/ADR-003_PHASE1_CLOSE_OUT.md)). The result of block Z is reported as it comes out;
  an earlier pass does not repair a failure here, and a pass here does not make it a first attempt.
* A gate result changes neither `current_phase` nor a gate definition. The owner decides after the report.

### Earlier blocks (context only)

Recomputed from the stored files, 10 seeds each.

| arm | blocks | block means `reward_pct` | block means `score_pct` | mean - 2 SE, `reward_pct` |
|---|---|---|---|---|
| Z0 | 1 (TASK-020) | 32.45 | 8.16 | 31.04 |
| Z1 | 6 (TASK-025: A-E, H) | 44.30 to 46.01 | 15.12 to 16.06 | 43.36 to 45.26 |
| Z2 | 8 (TASK-025: A-C, F-I; TASK-027: J) | 48.14 to 49.33 | 17.88 to 19.01 | 47.38 to 48.62; 7 of 8 above 47.40 |
| Z3 | 1 (TASK-027: J) | 49.61 | 19.88 | 48.52 |
| Z4 | 5 (TASK-025: C, F-I) | 47.14 to 50.72 | 16.73 to 20.15 | 45.48 to 48.30 |

* So G1.0 is likely to pass. G1.1 is likely to pass but not safe: one block of Z2 missed the line.
* **Craftax is now 1.7.0.** The earlier blocks of Z1-Z4 ran with 1.6.1 (jax 0.11.1 on T4 or 0.10.2 on the PC GPU; now 0.12.1 on T4). The Z0 files record no package versions. **Earlier blocks are reported beside block Z and are never pooled with it or compared with it as one lane.**
* Differences between arms inside block Z are paired by seed and descriptive. No line is registered for them.

### Smoke, before block Z

* Each of the five commands at `--steps 100000` (98,304 executed) on **tuning seed 7600** (evaluation seed 7982). Role `tune`, protocol `EP-A-mini`, no gate id.
* **Pass:** the run ends, values are finite, `validate()` accepts the file, env steps are 98,304, `params_total` is as above, the stored config equals the source except `total_steps`, and the saved parameters load.
* **The scores decide nothing.** After a failed smoke only defects are fixed, by dated amendment. A setting of an arm is not a defect.
* **Seeds checked on 2026-12-26:** 192-201, 574-583, 7600 and 7982 occur in no result file name and in no seed field of the readable result files. 7600 and 7982 do not occur in `docs/core/STATE.yaml`; the block-Z seeds occur there only
  as reserved and unused. About 940 JSON files were unreadable Git LFS pointers; for them only the names were checked.

## 2. E1 extension

W0, W2, X0 and X1 of TASK-046. Arms, settings, event table, prequential scoring and headline range (last 30 %, updates 172-244) are those of the
[TASK-046 README](../2026-12-23_predictor_ab_oracle_limits/README.md) and its amendments, same code paths. Protocol `diag-predictor-ab`, role `diag`, no gate.

| step | seeds | lane | runner |
|---|---|---|---|
| transition logs | 7402, 7403 | Kaggle T4 | `run_translog.py` |
| W0 | 7402, 7403 (7400, 7401 exist, T4) | Kaggle T4 | `run_predictor_v3.py` |
| W2 | 7402, 7403 (7400, 7401 exist, T4) | Kaggle T4 | `run_predictor_tok.py` |
| X0, X1 | **7400, 7401, 7402, 7403** | Kaggle CPU | `run_predictor_trees.py`, 200 rounds, 3 threads, `xgboost-cpu` 3.5.0 |

* **Trees run on all four seeds**, because seeds 7400-7401 were run on the PC CPU. The decision uses the four Kaggle values. The old PC values are reported beside them. The logs of 7400-7401 are the old ones (kernel
  `dpod-t046-e1log`, checked by sha256).
* **W1 stays at 2 seeds.** It is not compared with 4-seed means without saying so.
* The timing gate of W2 (0.4 s per step) stays.

**Decision: the old lines on the mean of the 4 seeds, unrounded.** Pooled success accuracy >= 0.95, reward MSE ratio <= 0.30, inventory + intrinsics exact >= 0.80 (the owner's line), and pooled success recall >= 0.95 (the added validity
condition). SUFFICIENT = all four.

* Seeds 7400-7401 already gave the old verdicts, so the 4-seed mean is not independent of them. **The mean of the two new seeds is reported separately** and says whether each verdict repeats on new data.
* **Also listed, per seed with the number of successes:** success recall of `collect_iron`, `make_stone_pickaxe` and `make_stone_sword`. The pooled lines hide them: on the old seeds W2 found 0.0 / 4.2 % of 17 / 24 iron collections and
  X1 5.9 / 20.8 %. No line is registered for them. A type without a success has no recall.
* **No consequence for earlier decisions.** E3 stays NO-GO, and X1 stays the owner's choice for the later phases. A changed verdict is reported as such.

## 3. Lane rerun of the oracle: reading fixed now

TASK-046 left one doubt: the 1:1 oracle at horizon 1 gave 51.75 on Kaggle (`r1`, seeds 7400-7403) and 55.53 on the PC (`F_sim_sim` of TASK-041, seeds 7100-7101). `F_sim_sim` is rerun **on Kaggle on seeds 7100-7101**, with the control
C0 on the same seeds. It uses the simulator as model: an upper-bound control, never a gate.

| PC value | 7100 | 7101 | mean `reward_pct` |
|---|---|---|---|
| `F_sim_sim` ([results/F](../2026-11-25_dyna_g12/results/F)) | 54.92 | 56.14 | 55.53 |
| control C0 of the same task ([results/S1](../2026-11-25_dyna_g12/results/S1)) | 48.74 | 47.94 | 48.34 |

* **Rule:** if the paired difference PC - Kaggle of `F_sim_sim` is above 2.0 while the control differs by at most 1.0 (absolute), the lanes differ for the imagined-update path. Otherwise it is a seed effect.
* **With 2 seeds this is suggestive only.** The control's limit is close to the noise: the same C0 on the same PC and seeds gave 48.34 in TASK-041 and 49.27 in TASK-044.
* If both differ (oracle above 2.0 and control above 1.0), the wording of the rule says "seed effect", but that does not follow. The report then says "not resolved".
* The rerun changes no verdict. E3 stays NO-GO.
* Its job file comes with the amendment for reruns (section 5).

## 4. Compute

**Kaggle only**: private kernels, pins of `scripts/kaggle_predab.py` (craftax 1.7.0, jax 0.12.1, flax 0.12.12, optax 0.2.9, numpy 2.5.5). GPU jobs on 2 x T4, one run per GPU. **At most two GPU kernels at once.** Tree jobs on CPU kernels.

| kernel | jobs | session hours, expected |
|---|---|---|
| `t048-smoke` | 5 smokes | 0.3 |
| `t048-z-a` | seeds 192-196, all five arms, 25 runs | 2.1 |
| `t048-z-b` | seeds 197-201, all five arms, 25 runs | 2.1 |
| `t048-e1log` | 2 logs | 0.2 |
| `t048-e1w` | W0 and W2, 2 seeds each | 3.7 |
| lane rerun | `F_sim_sim` and C0, 2 seeds each | 0.4 |
| setup | 6 kernels x 2 min | 0.2 |
| **sum, GPU** | | **9.0** |
| `t048-e1x-s7400` to `-s7403` | X0, then X1; CPU, no GPU quota | about 3.5 to 7 each |

* Expected seconds per run on a T4: Z0-Z2 480, Z3 600, Z4 950. The tree time is a guess: the PC needed about 3.4 h per seed for both arms.
* **`t048-z-a` and `t048-z-b` are built from the same pushed, clean commit.**
* **Quota:** 30 h per week, next refresh 2027-01-02 09:00 JST. TASK-047 used 2.46 h of this week, so about 27.5 h should be left. The quota is read before the first push.
* **Quota rule:** if the projected hours of the whole task (with the reruns of section 5) exceed what is left of the week, W0 is dropped first, then the E1 extension. Block Z is not reduced.

## 5. Rules

* **Crash:** a run that ends before its evaluation is repeated **once on the same seed** and is recorded as a failure (`mlflow_ingest.py --record-failure`) either way. A run skipped by the kernel's time limit was never started; it is run later on the same seed.
* **Second crash on the same seed:** no replacement seed. The arm is reported with the seeds it has, and its gate counts as not passed.
* **A finished bad run is a result.** It is not repeated.
* **No interim look changes anything.** All 50 runs of block Z are started, whatever the first ones show.
* **Reruns of non-conforming secondary results** (e.g. TASK-041, no evaluator commit) are added by a dated amendment **before they run**. They use the original seeds and role, and both values are reported.
* **Efficiency** of Z1-Z4 is **descriptive and post hoc, not a registered gate**: `params_total`, `params_deployed`, wall seconds, GPU-hours, env steps per second (999,424 / `train_seconds`, compilation included). Two runs share a machine, so times are those of this
  lane only.

## 6. Critical review

| check | finding |
|---|---|
| leakage, oracle (P3, P4) | None in block Z: the policy sees its own past observations and actions; the auxiliary losses of Z2-Z4 use executed transitions only. The lane rerun uses the simulator and is labelled so. E1 predictors never influence a policy |
| game knowledge (P5) | None in block Z. The relational features of X1 are admissible by owner ruling of 2026-12-26 |
| seeds (P8) | 192-201 / 574-583 are used once. No best seed, no best checkpoint |
| equal effort (P9) | **Not equal, and disclosed.** Z2 and Z3 come from about 30 configurations x 4 tuning seeds, Z1 was not re-tuned after that, Z0 had 16 trials x 2 seeds. Every result file states its own budget |
| counted steps (P10), parameters (P11) | 999,424 per run, no other data. `params_total` includes the auxiliary heads |
| can the test fail? | Yes: G1.2 is expected to fail, and G1.1 missed its line in one of eight blocks |

**Claims that would not follow**

* From G1.0 or G1.1: "better than the paper's agent". Observation and network differ.
* From Z4 near Z2 with fewer parameters: "the architecture is more efficient". Z4 takes about twice the time per run, has another number of epochs, and no equivalence test is registered.
* From Z3 above Z2: "the latent prediction helps". TASK-027 found +0.28 +- 0.60 on 10 seeds.
* From the G1.2 failure: "G1.2 cannot be reached at 1M steps". It covers this configuration.

## 7. Names and files

| what | name |
|---|---|
| job files | `jobs/t048-smoke.json`, `t048-z-a.json`, `t048-z-b.json`, `t048-e1log.json` |
| job files after the logs | `jobs/t048-e1w.json`, `jobs/t048-e1x-s<seed>.json` |
| results | `results/{SMOKE,Z,E1}/`: `Z0__s192.json`, `translog__s7402.json`, `W2__s7402.json`, `X1__s7400.json` and so on |

* `python3 docs/experiments/2026-12-26_phase1_final/make_jobs.py` writes the first four. The sources under `output/` must be real files: `git lfs pull --include 'output/phase1/final_1000k_t020/ppo_gru__s42.json,output/phase1/push_t025/finalH/G4__s152.json,output/phase1/push_t025/finalI/TP1h__s162.json'`.
* `make_jobs.py --after-logs` writes the W0, W2 and tree jobs. They carry the policy record of the log run in `DPOD_POLICY_RECORD`, so the two new records must be in `results/E1/` first. Build with `--kernel-source bfloat16/dpod-t048-e1log` for seeds
  7402-7403 and `--kernel-source bfloat16/dpod-t046-e1log` for 7400-7401; the trees also with `--lane cpu`.
* The script warns if a runner does not know a flag of a job. Such a kernel must not be built.
* All arms and parameters are already in `MODEL_REGISTRY.yaml` and `MLFLOW_PARAM_NAMES.yaml`.

## Amendments
