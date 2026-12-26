# What happens to the failing results (TASK-20261226-048, a4)

One entry per failing row of [CONFORMANCE.md](CONFORMANCE.md). Either the runs are repeated, or the result is left out and a conforming one carries the claim.

**Reruns: 38 runs, about 540 T4 minutes** (9 GPU-hours, about 4.5 session hours on 2 x T4), plus two seeds of X0 and X1 on a Kaggle CPU kernel without GPU quota. Basis: 7.5 min for a control and 15 min for a Dyna run of 1M steps.
In TASK-046 the oracle arms took 9 to 11 min, so this is on the high side. With the 9.0 session hours of the
[pre-registration](../../../experiments/2026-12-26_phase1_final/README.md) the sum is about 13.5, and about 27.5 were expected to be left this week.

Rules: same config, seeds, role and protocol as the original file; Kaggle, craftax 1.7.0; clean pushed commit with an evaluator commit recorded. A dated amendment precedes the runs. Old and new values are both reported, only the new ones are quoted.
The new files need their own rows in CONFORMANCE.md.

## Rerun

| result | arm | seeds | role, protocol | original files | T4 min | why the paper needs it |
|---|---|---|---|---|---|---|
| T041-C0 | GRU-TP control | 7100-7103 | tune, EP-A-tuning | `2026-11-25_dyna_g12/results/S1/C0__s*.json` | 30 | control of every Dyna arm; seeds 7100-7101 also serve the lane check |
| T041-L1 | learned Dyna, model v1 | 7100-7103 | tune, EP-A-tuning | `2026-11-25_dyna_g12/results/S1/L1__s*.json` | 60 | the learned model costs reward |
| T041-L2 | learned Dyna, model v2 | 7100-7103 | tune, EP-A-tuning | `2026-11-25_dyna_g12/results/S2/L2__s*.json` | 60 | as L1, best learned arm |
| T041-L3 | as L2, horizon 4 | 7100-7103 | tune, EP-A-tuning | `2026-11-25_dyna_g12/results/S3/L3__s*.json` | 60 | a shorter horizon does not repair it |
| T041-L4 | as L2, conditioned on the GRU state | 7100-7103 | tune, EP-A-tuning | `2026-11-25_dyna_g12/results/S4/L4__s*.json` | 60 | the agent's state does not repair it |
| T041-O1 | simulator as model, 1:1 | 7100-7103 | tune, oracle-upper-bound | `2026-11-25_dyna_g12/results/S1/O1__s*.json` | 60 | upper bound: the update itself works |
| T041-O2 | simulator as model, 2:1 | 7100-7103 | tune, oracle-upper-bound | `2026-11-25_dyna_g12/results/S2/O2__s*.json` | 60 | upper bound with more imagined data |
| T041-F_sim_sim | horizon 1, simulator for all | 7100-7101 | tune, oracle-diag-factorial | `2026-11-25_dyna_g12/results/F/F_sim_sim__s*.json` | 30 | factorial, and the lane check |
| T041-F_sim_model | horizon 1, learned reward | 7100-7101 | tune, oracle-diag-factorial | `2026-11-25_dyna_g12/results/F/F_sim_model__s*.json` | 30 | the reward model is the larger error |
| T041-F_model_sim | horizon 1, learned observation | 7100-7101 | tune, oracle-diag-factorial | `2026-11-25_dyna_g12/results/F/F_model_sim__s*.json` | 30 | the observation model is the smaller error |
| T041-F_model_model | horizon 1, both learned | 7100-7101 | tune, oracle-diag-factorial | `2026-11-25_dyna_g12/results/F/F_model_model__s*.json` | 30 | completes the factorial |
| cmp-T044-T041 | `F_sim_modelv3`: learned reward with episode memory | 7100-7101 | tune, oracle-diag-factorial | `2026-12-22_reward_memory/results/F_sim_modelv3__s*.json` | 30 | the improved reward model, on one lane with the factorial |
| T046-X0 | trees, no memory | 7400-7401 | diag, diag-predictor-ab | `2026-12-23_predictor_ab_oracle_limits/results/E1/X0__s*.json` | 0 | reference without memory in the predictor table; CPU, 1.6 h per seed on the PC |
| T046-X1 | trees, relational features and memory | 7400-7401 | diag, diag-predictor-ab | `2026-12-23_predictor_ab_oracle_limits/results/E1/X1__s*.json` | 0 | the predictor chosen for the later phases; CPU, 1.8 h per seed on the PC |

* Paths start at `docs/experiments/`. The originals of L2-L4 and all F cells ran with `--xla_gpu_autotune_level=0`, C0, L1, O1 and O2 without it. **Use one setting for all reruns.**
* C0 and `F_sim_sim` on seeds 7100-7101 are the lane rerun of the pre-registration (section 3). They are run once and counted here; the pre-registration's 9.0 hours already hold 0.4 h of them.
* X0 and X1 on seeds 7402-7403 are the E1 extension, not a repair, and are not counted here.

These comparisons fail only because of the runs above. They need no run of their own:

| result | decision |
|---|---|
| cmp-T041 | rerun: rebuilt from the new T041 files |
| cmp-r1-Fsimsim | rerun: with the new `F_sim_sim`, both arms on T4. The seeds still differ (7400-7403 and 7100-7101), so it stays unpaired |
| cmp-E1-all | rerun: with the Kaggle runs of X0 and X1 |
| cmp-E3-line | rerun: decided by the lane check. If its registered rule says "seed effect", the finding is closed and the row is judged again. If it says "lanes differ" or stays unresolved, leave the verdict out; cmp-E3-E2 carries the result |

## Leave out

| result | why no rerun | what carries the claim instead |
|---|---|---|
| T027-R1 | 48 runs; screening | cmp-T026 for learning rate, entropy, gamma and width 512. Learning-rate shape and lambda 0.9: no claim |
| T027-R3, T027-R4, T027-R6 | nearly all arms use the contested reward | none needed: deviations section, without numbers |
| T027-R5, T027-R5c | the final block answers the question better | cmp-T027-J: latent prediction gives no reward gain on 10 fresh seeds; cmp-T027-R2 for the coefficients |
| T027-J-rs0lp1, T027-J-rs0w512, T027-K-rs0w512, cmp-T027-J-rs0 | a rerun cannot answer an owner ruling (P5) | nothing. Deviations section only, as contested; cmp-T027-J is the clean result of the block |
| T028-RP4 | two of four runs diverged; a repeat would measure the same instability | cmp-T028-reuse (RP2, RP4e2) and cmp-T043 |
| T041-D | one seed, a diagnostic of L1 | the rerun of T041-L1, whose files now store the same model diagnostics |
| T044-heads | only a missing field, but the claim is secondary (about 40 T4 min for two seeds) | the rerun of `F_sim_modelv3`: with memory the reward model still costs reward. "Missing history is not the main cause" is then not claimed |
| cmp-GRUTP-G4-pooled | mixes lanes | cmp-GRUTP-G4-T4 |
| pool-GRUTP-all, pool-TP1h-all, pool-G4-all | mix lanes | pool-GRUTP-T4, pool-TP1h-T4, pool-G4-T4, or the single blocks |
| cmp-TP1h-GRUTP, cmp-TP1h-G4 | equal tuning cannot be added afterwards | no superiority or equivalence claim. Block Z has both arms on the same seeds and one lane, but the same unequal tuning: values side by side, no conclusion |
| cmp-T028-T043 | mixes lanes and craftax versions | cmp-T028-reuse and cmp-T043, each against its own control |
| cmp-controls | mixes lanes and craftax versions | each control inside its own experiment; block Z for the arms on one lane |
