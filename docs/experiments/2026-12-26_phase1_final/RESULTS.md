# Block Z: final Phase-1 gate block (TASK-20261226-048, b9)

Rules, fixed before the runs: [README.md](README.md). More tables: [TABLES_Z.md](TABLES_Z.md). Both files are written by `scripts/aggregate_phase1_final.py` from the 50 files in [results/Z](results/Z); do not edit them by hand. `python3 scripts/aggregate_phase1_final.py --check` compares every line with the files.

## Gate verdicts

| verdict | arm | rule (`reward_pct` / `score_pct`) | `reward_pct` | `score_pct` | mean - 2 SE | reward / score met | `params_total` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **G1.0 PASS** | Z1 `gru256+ln+skip` | mean >= 42.7 / 9.6 | 47.10 ± 0.33 | 16.68 ± 0.49 | 46.44 / 15.69 | yes / yes | 1,012,884 |
| **G1.1 PASS** | Z2 `gru256+ln+skip+tp1` | mean - 2 SE > 47.40 / 10.71 (`MFRL_4M_reimpl`), `params_total` <= 4.0M | 49.26 ± 0.40 | 18.57 ± 0.57 | 48.47 / 17.44 | yes / yes | 1,254,358 |
| **G1.2 FAIL** | Z3 `gru256+ln+skip+tp1+lp1k3` | mean - 2 SE > 55.49 / 16.77 (`MFRL_best`) | 49.30 ± 0.54 | 19.71 ± 0.58 | 48.22 / 18.56 | **no** / yes | 1,521,622 |

* **G1.2 fails on reward, as the README expected before the runs.** The bound is 7.27 points under the line, the mean 6.19. The score part is met (18.56 > 16.77). A gate needs both.
* **G1.1: this is the third pre-registered gate block of the same arm** (A failed, I passed, Z passes). Whether G1.1 is closed is the owner's ruling; see [Earlier attempts](#earlier-attempts).
* **Observation caveat for every comparison here:** the references (Dedieu et al. 2025, Table 1) use the image observation, our runs the 1345-d symbolic one. The rule also treats the reference as exact; its own SE is 0.58 / 0.29 (`MFRL_4M_reimpl`) and 1.33 / 1.11 (`MFRL_best`).
* No gate definition and no `current_phase` changes with this report. The roadmap closes a phase only when every gate passes; G1.2 does not.

## All arms

10 seeds per arm, mean ± SE. SE = sample SD / sqrt(10).

| id | arm | `reward_pct` | SD | `score_pct` | reward - 2 SE | score - 2 SE | episode length |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Z0 | `gru256` | 33.53 ± 0.57 | 1.79 | 9.26 ± 0.39 | 32.39 | 8.49 | 188.9 ± 1.7 |
| Z1 | `gru256+ln+skip` | 47.10 ± 0.33 | 1.05 | 16.68 ± 0.49 | 46.44 | 15.69 | 236.6 ± 6.4 |
| Z2 | `gru256+ln+skip+tp1` | 49.26 ± 0.40 | 1.25 | 18.57 ± 0.57 | 48.47 | 17.44 | 253.7 ± 3.5 |
| Z3 | `gru256+ln+skip+tp1+lp1k3` | 49.30 ± 0.54 | 1.71 | 19.71 ± 0.58 | 48.22 | 18.56 | 241.0 ± 3.7 |
| Z4 | `tfgru64x2w128+mem+pa+hs+tp1h` | 46.46 ± 1.60 | 5.07 | 15.99 ± 1.54 | 43.25 | 12.91 | 219.7 ± 8.6 |

**Information only, no gate:** read against the G1.1 rule, Z4 would be a **FAIL** (43.25 / 12.91 against 47.40 / 10.71; reward not met, score met). Its mean is also under the reward line, and its seeds spread most: 36.65 to 54.31.

## Every seed
`reward_pct` / `score_pct`. The evaluation seed is the train seed + 382.

| seed | Z0 | Z1 | Z2 | Z3 | Z4 |
| --- | --- | --- | --- | --- | --- |
| 192 | 32.85 / 8.75 | 45.77 / 17.42 | 50.11 / 20.56 | 49.70 / 19.23 | 47.34 / 15.05 |
| 193 | 35.65 / 10.48 | 46.40 / 16.99 | 50.69 / 19.23 | 49.22 / 21.31 | 50.44 / 21.26 |
| 194 | 31.80 / 9.41 | 47.73 / 16.38 | 47.53 / 15.76 | 45.97 / 16.89 | 36.65 / 5.57 |
| 195 | 33.17 / 8.82 | 48.81 / 18.98 | 48.69 / 16.55 | 47.90 / 16.89 | 48.76 / 21.37 |
| 196 | 30.20 / 6.37 | 47.66 / 17.06 | 50.94 / 21.23 | 50.94 / 20.89 | 48.93 / 17.03 |
| 197 | 34.61 / 9.89 | 47.59 / 17.04 | 48.92 / 17.94 | 47.71 / 18.40 | 44.60 / 13.89 |
| 198 | 34.30 / 10.10 | 47.80 / 16.33 | 50.43 / 20.26 | 50.64 / 19.70 | 41.35 / 14.23 |
| 199 | 32.60 / 8.94 | 45.60 / 13.22 | 47.87 / 18.90 | 51.10 / 20.97 | 43.29 / 15.23 |
| 200 | 33.91 / 9.20 | 46.18 / 15.35 | 49.50 / 18.01 | 50.92 / 21.93 | 54.31 / 21.94 |
| 201 | 36.19 / 10.66 | 47.50 / 17.99 | 47.92 / 17.29 | 48.93 / 20.94 | 48.88 / 14.34 |

## Paired differences
By seed, mean ± SE of the 10 differences. **Descriptive: no line was registered.** The single differences are in [TABLES_Z.md](TABLES_Z.md).

| difference | `reward_pct` | seeds above 0 | `score_pct` | seeds above 0 | what differs |
| --- | --- | --- | --- | --- | --- |
| Z1 - Z0 | +13.57 ± 0.67 | 10 | +7.41 ± 0.61 | 10 | network **and** recipe differ, so it shows the effect of neither |
| Z2 - Z1 | +2.16 ± 0.54 | 8 | +1.90 ± 0.81 | 7 | adds the transition-prediction auxiliary |
| Z3 - Z2 | +0.04 ± 0.48 | 5 | +1.14 ± 0.56 | 7 | adds the latent-prediction auxiliary |
| Z4 - Z2 | -2.80 ± 1.48 | 3 | -2.58 ± 1.50 | 3 | another network, 3 epochs instead of 4 |

## Earlier attempts

Shown beside block Z, **never pooled with it**: the earlier blocks ran with craftax 1.6.1 and other package versions, partly on another GPU. Each block has 10 seeds. Recomputed from the plain copies of the result files; every seed is in [TABLES_Z.md](TABLES_Z.md). Dates come from the task reports and the date of the recorded commit; the files carry none.

### G1.1: GRU-TP (`gru256+ln+skip+tp1`, the arm of Z2)

| block | task | date | seeds | lane | craftax | `reward_pct` | `score_pct` | mean - 2 SE | G1.1 relation met | status when it ran |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 025 | 2026-10-09 to 10-10 | 82-91 | local RTX 3060 Ti | 1.6.1 | 48.40 ± 0.51 | 18.59 ± 0.71 | 47.38 / 17.17 | **no** | **1st gate block**, registered before any of its results for this arm |
| B | 025 | 2026-10-09 | 92-101 | Kaggle T4 | 1.6.1 | 48.14 ± 0.33 | 17.88 ± 0.55 | 47.48 / 16.79 | yes | not gate evidence: GRU-TP became a candidate after it |
| C | 025 | 2026-10-09 to 10-10 | 102-111 | Kaggle T4 | 1.6.1 | 48.66 ± 0.50 | 18.42 ± 0.66 | 47.65 / 17.10 | yes | replication |
| F | 025 | 2026-10-10 | 132-141 | local RTX 3060 Ti | 1.6.1 | 48.28 ± 0.29 | 18.46 ± 0.46 | 47.69 / 17.54 | yes | replication; registered as unable to repair block A |
| G | 025 | 2026-10-10 | 142-151 | Kaggle T4 | 1.6.1 | 48.32 ± 0.40 | 18.92 ± 0.51 | 47.52 / 17.90 | yes | replication |
| H | 025 | 2026-10-10 | 152-161 | Kaggle T4 | 1.6.1 | 48.71 ± 0.44 | 18.51 ± 0.39 | 47.82 / 17.72 | yes | replication |
| I | 025 | 2026-10-10 | 162-171 | Kaggle T4 | 1.6.1 | 48.72 ± 0.36 | 18.82 ± 0.58 | 48.01 / 17.67 | yes | **2nd gate block**, registered after A failed |
| J | 027 | 2026-10-22 | 172-181 | Kaggle T4 | 1.6.1 | 49.33 ± 0.35 | 19.01 ± 0.46 | 48.62 / 18.09 | yes | same-seed control of another arm, no gate |
| **Z** | 048 | 2026-12-26 to 12-27 | 192-201 | Kaggle T4 | 1.7.0 | 49.26 ± 0.40 | 18.57 ± 0.57 | 48.47 / 17.44 | yes | **3rd gate block**, registered before its runs, after the pass of I |

Facts for the owner's ruling:
* **Block A, the first gate block, failed:** reward bound 47.38 against 47.40, short by 0.023. Its score part was met.
* **Block I, the second gate block, passed.** It was registered after the failure of A and after the first version of the TASK-025 report, before its own runs; the configuration was unchanged.
* **Block Z, the third gate block, passes** on new seeds and another craftax version. By its registration, a pass here does not make it a first attempt.
* Over the earlier blocks the relation holds in 7 of 8. No block of this arm is left out.
* The configuration was chosen on tuning seeds; no block was used to change it.

Other arms that were read against the G1.1 relation in TASK-024 and TASK-025 (Truck variants, 10 seeds per block):

| arm | what | blocks | relation met |
| --- | --- | --- | --- |
| E1 | Truck without the auxiliary loss | T024-1, T024-2, A, B, C, D, E, H | 0 of 8 |
| TP1 | Truck, loss through the action tokens | A, B | 0 of 2 |
| S2 | Truck, width 256 | T024-1 | 0 of 1 |
| S3 | Truck, model size 128, width 256 | T024-1 | 0 of 1 |
| X1 | Truck without candidate tokens | T024-2 | 0 of 1 |
| X5 | Truck, plain Transformer + GRU | T024-2 | 0 of 1 |
| TP1h | Truck, loss through a separate head; the arm of Z4 | C, F, G, H, I | 2 of 5 (F, H) |

TASK-024 first called block T024-1 of E1 a G1.1 pass, on its mean. Under the roadmap's relation it is a fail; TASK-025 corrected this. TP1 (block A) and TP1h (block I) also had a registered gate block, and both failed it.

### G1.0, G1.2 and Z4: the same arms in earlier blocks

| arm | gate | block | date | seeds | lane | craftax | `reward_pct` | `score_pct` | mean - 2 SE | rule met |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Z1 | G1.0 | T024-1 | 2026-10-07 | 62-71 | local RTX 3060 Ti | 1.6.1 | 45.68 ± 0.37 | 15.42 ± 0.33 | 44.94 / 14.76 | yes |
| Z1 | G1.0 | T024-2 | 2026-10-07 to 10-08 | 72-81 | local RTX 3060 Ti | 1.6.1 | 45.15 ± 0.47 | 15.54 ± 0.46 | 44.21 / 14.63 | yes |
| Z1 | G1.0 | A | 2026-10-09 to 10-10 | 82-91 | local RTX 3060 Ti | 1.6.1 | 45.16 ± 0.54 | 15.12 ± 0.53 | 44.08 / 14.06 | yes |
| Z1 | G1.0 | B | 2026-10-09 | 92-101 | Kaggle T4 | 1.6.1 | 45.32 ± 0.50 | 15.27 ± 0.43 | 44.32 / 14.41 | yes |
| Z1 | G1.0 | C | 2026-10-09 to 10-10 | 102-111 | Kaggle T4 | 1.6.1 | 46.01 ± 0.64 | 15.89 ± 0.33 | 44.72 / 15.23 | yes |
| Z1 | G1.0 | D | 2026-10-10 | 112-121 | local RTX 3060 Ti | 1.6.1 | 44.30 ± 0.47 | 15.14 ± 0.58 | 43.36 / 13.98 | yes |
| Z1 | G1.0 | E | 2026-10-09 to 10-10 | 122-131 | Kaggle T4 | 1.6.1 | 45.73 ± 0.24 | 16.06 ± 0.30 | 45.26 / 15.46 | yes |
| Z1 | G1.0 | H | 2026-10-10 | 152-161 | Kaggle T4 | 1.6.1 | 45.16 ± 0.56 | 15.54 ± 0.41 | 44.03 / 14.71 | yes |
| Z1 | G1.0 | **Z** | 2026-12-26 to 12-27 | 192-201 | Kaggle T4 | 1.7.0 | 47.10 ± 0.33 | 16.68 ± 0.49 | 46.44 / 15.69 | yes |
| Z3 | G1.2 | J | 2026-10-22 | 172-181 | Kaggle T4 | 1.6.1 | 49.61 ± 0.55 | 19.88 ± 0.41 | 48.52 / 19.06 | **no** |
| Z3 | G1.2 | **Z** | 2026-12-26 to 12-27 | 192-201 | Kaggle T4 | 1.7.0 | 49.30 ± 0.54 | 19.71 ± 0.58 | 48.22 / 18.56 | **no** |
| Z4 | none (G1.1 relation) | C | 2026-10-09 to 10-10 | 102-111 | Kaggle T4 | 1.6.1 | 50.23 ± 1.70 | 19.84 ± 1.36 | 46.82 / 17.12 | **no** |
| Z4 | none (G1.1 relation) | F | 2026-10-10 | 132-141 | local RTX 3060 Ti | 1.6.1 | 50.72 ± 1.21 | 20.15 ± 1.28 | 48.30 / 17.60 | yes |
| Z4 | none (G1.1 relation) | G | 2026-10-10 | 142-151 | Kaggle T4 | 1.6.1 | 47.14 ± 0.83 | 16.73 ± 0.83 | 45.48 / 15.06 | **no** |
| Z4 | none (G1.1 relation) | H | 2026-10-10 | 152-161 | Kaggle T4 | 1.6.1 | 49.93 ± 1.21 | 19.00 ± 1.21 | 47.51 / 16.57 | yes |
| Z4 | none (G1.1 relation) | I | 2026-10-10 | 162-171 | Kaggle T4 | 1.6.1 | 48.78 ± 0.96 | 17.49 ± 0.83 | 46.85 / 15.83 | **no** |
| Z4 | none (G1.1 relation) | **Z** | 2026-12-26 to 12-27 | 192-201 | Kaggle T4 | 1.7.0 | 46.46 ± 1.60 | 15.99 ± 1.54 | 43.25 / 12.91 | **no** |

* Baselines with older recipes failed G1.0 before TASK-024 ([its RESULTS.md](../2026-10-05_truck_scale_study/RESULTS.md)). The Z0 block of TASK-020 is not shown: [EVIDENCE_STORE.md](EVIDENCE_STORE.md) marks its files as not quotable.
* The mean of Z1 is above all its earlier blocks and the mean of Z4 below all of its own. Versions, lane and seeds differ, so neither is a finding.
* Arms with a changed reward coefficient (P5-contested) are not gate evidence and are left out.

## Efficiency (post hoc, not a registered gate)

| arm | `params_total` | `params_deployed` | `train_seconds` | `wall_seconds` | GPU-hours per run | env steps per second | `reward_pct` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Z1 | 1,012,884 | 879,763 | 290 (284 to 305) | 371 (363 to 387) | 0.103 (0.101 to 0.108) | 3451 (3282 to 3516) | 47.10 ± 0.33 |
| Z2 | 1,254,358 | 879,763 | 343 (338 to 349) | 425 (417 to 440) | 0.118 (0.116 to 0.122) | 2918 (2860 to 2958) | 49.26 ± 0.40 |
| Z3 | 1,521,622 | 879,763 | 351 (349 to 355) | 440 (430 to 450) | 0.122 (0.119 to 0.125) | 2846 (2819 to 2866) | 49.30 ± 0.54 |
| Z4 | 484,117 | 283,410 | 719 (698 to 732) | 816 (780 to 839) | 0.227 (0.217 to 0.233) | 1391 (1365 to 1431) | 46.46 ± 1.60 |

Mean (minimum to maximum) over 10 runs, one Tesla T4 per run.

| reference | parameters | `reward_pct` | `score_pct` | source |
| --- | --- | --- | --- | --- |
| `MFRL_4M_reimpl` | 4.0M | 47.40 ± 0.58 | 10.71 ± 0.29 | Dedieu et al. 2025, Table 1 |
| `MFRL_best` | 55.6M | 55.49 ± 1.33 | 16.77 ± 1.11 | Dedieu et al. 2025, Table 1 |

* **A parameter ratio against these references is not a like-for-like efficiency gain.** They read images and need a visual encoder; our arms get the 1345-d symbolic observation, which already names the objects. So no ratio is given.
* `params_total` includes the auxiliary heads, which are dropped after training (`params_deployed`).
* `train_seconds` includes compilation. `wall_seconds` adds the evaluation, not the start of the process or the queue. GPU-hours = `wall_seconds` / 3600. Env steps per second = 999,424 / `train_seconds`.
* Two runs shared one machine, so the times hold for this lane only. No training time of the references is recorded in the roadmap.
* **Fewer parameters did not mean less compute:** Z4 has the fewest and trains 2.1 times as long as Z2, with 3 epochs instead of 4.

## What does not follow

* **Nothing here tests the proposed architecture.** No arm contains planning, search, a learned model used for decisions, or open-loop action proposals. Z2 and Z3 are recurrent PPO (a GRU) with auxiliary prediction losses; the auxiliary heads do not choose actions.
* **G1.0 or G1.1 is not "better than the paper's agent".** Observation and network differ.
* **Z3 is not shown to be better than Z2.** `reward_pct`: +0.04 ± 0.48. `score_pct`: +1.14 ± 0.56, about 2 SE; block J had +0.86 ± 0.38. The score gain has the same sign in both blocks, but no line was registered for it, so it is a lead and not a result. Equality on reward is not shown either.
* **Z4 with fewer parameters is not "more efficient".** See its time and its spread above.
* **The G1.2 failure does not show that the line cannot be reached at 1M steps.** It covers this configuration.
* **Tuning effort was not equal** (P9): about 30 configurations x 4 tuning seeds stand behind Z2 and Z3, 16 trials x 2 seeds behind Z0, and Z1 was not re-tuned afterwards. The arm differences carry this bias.

## Conformity

* 50 of 50 runs finished, none repeated ([RUNLOG.md](results/Z/RUNLOG.md)). Phase 1, protocol EP-A, role `final`, symbolic 1345-d observation, 999,424 env steps per run and 0 auxiliary steps, 256 evaluation episodes per seed, no episode cut off, final parameters.
* Code `f9158af4` (clean), evaluator `733a0860`, Kaggle Tesla T4, craftax 1.7.0, jax 0.12.1. The files record their tuning budget.
* `--check` also recomputes both metrics from the 22 stored rates of every run and compares the files with their Git LFS ids under `output/phase1/final_t048/Z/`.
* Seeds 192-201 / 574-583 are used up.
