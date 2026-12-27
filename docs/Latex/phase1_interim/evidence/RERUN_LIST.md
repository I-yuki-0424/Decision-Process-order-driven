# What happens to the failing results (TASK-20261226-048, a4; closed by c1)

One entry per failing row of [CONFORMANCE.md](CONFORMANCE.md). Either the runs were repeated, or the result is left out and a conforming one carries the claim.

**Status 2026-12-27: closed. No rerun is open.** All 38 GPU reruns and the four tree runs exist and pass. The old files keep their `fail` rows and stay out of the paper.

## For the planner

* **`scripts/paper/check_numbers.py` rejects files that pass.** It refuses a file as soon as *any* failing row names it, also a failing comparison or pool. 38 passing rows are hit, among them T048-Z2 (the G1.1 arm), T048-Z4, T027-J-GRUTP, T028-S1M,
  T043-C0, T046-W0, T046-W2, T046-E2-C0, all of T046-E3 and T047-C0, so a build without `--draft` cannot pass. Proposed fix, not made here: in `conformance()`, a failing row whose id starts with `cmp-` or `pool-` must not mark its files as bad.
  The comparison itself then has to be kept out by reading, or by a check of the file sets a derived number uses.
* **Failing and possibly wanted by the paper:** `cmp-E3-line` (the NO-GO against the line 56.5) and `cmp-Z-truck` (Truck against GRU-TP in block Z). Neither can be repaired by a run that is planned. What to write instead is in the last two tables.
* **For the deviations section:** the two rerun kernels were built from two commits with identical code, against amendment 1.

## Rerun, done

Original files: `docs/experiments/2026-11-25_dyna_g12/results/` (T041) and `2026-12-23_predictor_ab_oracle_limits/results/E1/` (T046). New files: `docs/experiments/2026-12-26_phase1_final/results/RERUN/` and `E1/`.

| result | replaced by row |
|---|---|
| T041-C0 | T048-C0 |
| T041-L1 | T048-L1 |
| T041-L2 | T048-L2 |
| T041-L3 | T048-L3 |
| T041-L4 | T048-L4 |
| T041-O1 | T048-O1 |
| T041-O2 | T048-O2 |
| T041-F_sim_sim | T048-F_sim_sim |
| T041-F_sim_model | T048-F_sim_model |
| T041-F_model_sim | T048-F_model_sim |
| T041-F_model_model | T048-F_model_model |
| T046-X0 | T048-X0 |
| T046-X1 | T048-X1 |
| cmp-T041 | cmp-R-learned, cmp-R-oracle, cmp-R-factorial |
| cmp-T044-T041 | cmp-R-memory (with the new T048-F_sim_modelv3) |
| cmp-r1-Fsimsim | cmp-R-r1-Fsimsim, unpaired |
| cmp-E1-all | cmp-E1-4seeds; W1 stays in cmp-E1-W with 2 seeds |

## Decided by the lane check

| result | decision |
|---|---|
| cmp-E3-line | **left out.** The registered rule gave "not resolved" (RESULTS_RERUN.md), and the check on the PC was not run (L0.md). By the rule set here before the reruns, the verdict against 56.5 is then not quoted. cmp-E3-E2 carries the result: on one lane the filtered oracle arms are compared with the unfiltered ones and the control. That the project decided NO-GO is history and may be told as such |

## Leave out

| result | why no rerun | what carries the claim instead |
|---|---|---|
| T027-R1 | 48 runs; screening | cmp-T026 for learning rate, entropy, gamma and width 512. Learning-rate shape and lambda 0.9: no claim |
| T027-R3, T027-R4, T027-R6 | nearly all arms use the contested reward | none needed: deviations section, without numbers |
| T027-R5, T027-R5c | the final block answers the question better | cmp-T027-J: latent prediction gives no reward gain on 10 fresh seeds; cmp-T027-R2 for the coefficients |
| T027-J-rs0lp1, T027-J-rs0w512, T027-K-rs0w512, cmp-T027-J-rs0 | a rerun cannot answer an owner ruling (P5) | nothing. Deviations section only, as contested; cmp-T027-J is the clean result of the block |
| T028-RP4 | two of four runs diverged; a repeat would measure the same instability | cmp-T028-reuse (RP2, RP4e2) and cmp-T043 |
| T041-D | one seed, a diagnostic of L1 | T048-L1, whose files store the same model diagnostics |
| T044-heads | only a missing field, but the claim is secondary (about 40 T4 min for two seeds) | cmp-R-memory: with memory the reward model still costs reward. "Missing history is not the main cause" is then not claimed |
| cmp-GRUTP-G4-pooled | mixes lanes | cmp-GRUTP-G4-T4 |
| pool-GRUTP-all, pool-TP1h-all, pool-G4-all | mix lanes | pool-GRUTP-T4, pool-TP1h-T4, pool-G4-T4, or the single blocks |
| cmp-TP1h-GRUTP, cmp-TP1h-G4, cmp-Z-truck | equal tuning cannot be added afterwards | no superiority or equivalence claim. Block Z has both arms on the same seeds and one lane, but the same unequal tuning: values side by side, no conclusion |
| cmp-T028-T043 | mixes lanes and craftax versions | cmp-T028-reuse and cmp-T043, each against its own control |
| cmp-controls | mixes lanes and craftax versions | each control inside its own experiment; block Z for the arms on one lane |
