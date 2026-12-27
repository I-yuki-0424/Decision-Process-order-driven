# Independent audit of the interim paper and its evidence package

TASK-048 d1, 2026-12-27. Audited tree: `e143a0e` (origin/main). The auditor changed no file except this one. Metrics were recomputed with
code written for this audit, not with `build_numbers.py`. Paths are relative to `docs/Latex/phase1_interim/` unless they start with `docs/` or `scripts/`.

## Verdict

**Do not release as is: one sentence is false and must be corrected (F1). It touches no number of the paper.** After that and the should-fix points, no obstacle was found.

- **Numbers hold.** 2,577 values checked, 0 mismatches.
- **Gate verdicts hold.** G1.0 met (Z1), G1.1 met (Z2), G1.2 not met (Z3, 7.27 points of reward short). Block Z ran as registered.
- **The evidence package holds.** All hashes, commits, commands and the conformance rows re-checked agree.
- **The wording is a little too kind in two places** (F2, F3) and compares with the reference more firmly than the evidence allows in one (F4).
- **`check_numbers.py` has two blind spots** (F6). No wrong number was found behind them.

Findings: 1 must fix, 5 should fix, 5 notes.

## Findings

### F1. Must fix: the paper says the training times of the reference agents are not available

- **Place:** `sections/06_efficiency.tex:44`, "We have no training times of the two reference agents to set against ours."
- **Evidence:** Table 1 of the cited paper (Dedieu et al. 2025, arXiv HTML v3) has a column "Time (min)". It gives 26 for `MFRL_4M_reimpl` and 15 for `MFRL_best`.
  The text also gives 15 minutes on one A100 for the latter.
- **Fix:** say that the paper reports these times on other hardware, so they cannot be compared with ours. If the times are quoted, name the hardware and form no ratio.

### F2. Should fix: a negative result about the candidate tokens is softened

- **Place:** `sections/07_architecture_parts.tex:57`, "The gap hides no success: the project's own reports claim no benefit from the candidate tokens, neither as input nor as the place of the prediction."
- **Evidence:** for the place of the prediction the report shows a loss, not just no benefit. `docs/experiments/2026-10-08_phase1_push/RESULTS.md:107` gives prediction through the
  token minus plain Truck as -2.03 ± 1.11 reward (2 blocks, z -1.8). Line 99 gives -3.49 ± 0.86 against the GRU with the same task. Recomputed from the files, paired by seed:
  -0.93 ± 1.66 (block A) and -2.51 ± 0.99 (block B) against plain Truck; -1.18 ± 1.54 and -4.42 ± 1.00 against GRU-TP.
- **Fix:** say that the report found this form worse than Truck without the task, that the runs are unaudited and that no value is quoted. Or audit the 20 files and add a row. Align the row in the
  table at line 18 and the item at `sections/08_deviations.tex:53`.

### F3. Should fix: the withdrawn claim for Truck is not disclosed

- **Place:** `sections/07_architecture_parts.tex` (Section 7.1) and `sections/08_deviations.tex:10` (Section 8.1).
- **Evidence:** `docs/experiments/2026-10-08_phase1_push/RESULTS.md:21` and `:96` claim that Truck beats the tuned GRU baseline in all 8 blocks (+1.77 ± 0.44 reward, 80 seeds each). The paper says
  correctly that tuning was unequal and that it makes no such comparison. It does not say that the project had made this claim and no longer upholds it. A reader of the repository will find it.
- **Fix:** one sentence in 8.1: an earlier project report claimed an advantage of Truck over the GRU; it does not count because of the unequal tuning (P9). No value is needed.

### F4. Should fix: "Simulator data closes most of it" compares levels across an open lane question

- **Place:** `sections/04_why_not_g12.tex:233-236` (Section 4.8).
- **Evidence:** the paragraph sets oracle gains against the distance between our control and `MFRL_best`. It names the image/symbolic difference, the tuning seeds and the upper-bound status. It does not name
  the possible lane offset of the oracle arms, although `evidence/CONFORMANCE.md:281` fails `cmp-E3-line`, a verdict against a fixed line, partly for that reason.
- **Fix:** point to the open lane question in Section 8, and change the lead sentence to the gain over the control, for example "With enough simulator data the gain is as large as the gap".

### F5. Should fix: the caption of Table 2 is wrong about Z0

- **Place:** `sections/02_methods.tex:31-32`, "The count of Z0 is not listed here because no such file is among the sources of this paper."
- **Evidence:** the ten Z0 files of block Z are sources of the paper and store `params_total` 875,538 (deployed 809,489). The four counts that are listed equal those in the block Z files.
- **Fix:** read all five counts from block Z and remove the sentence.

### F6. Should fix: two kinds of error pass `check_numbers.py`

- **Place:** `scripts/paper/check_numbers.py`; rules in `numbers/README.md`.
- **Evidence:** see point 7 below. (a) A macro that selects another passing arm is accepted once the files are regenerated: `\dpGatesZTwoRewardMean` was pointed at the Z3 files and became 49.30 with exit
  code 0. (b) Bare integers typed in the text are accepted ("61 percent", "forty-nine points").
- **Fix:** bind the arm in a macro name to the arm in its selection, and report typed integers next to "percent", "points" or "seeds". If not done, state both limits in `numbers/README.md`.

### F7. Note: the tuning gain of latent prediction is the best of four settings

- **Place:** `sections/04_why_not_g12.tex:89` and Table 9.
- **Evidence:** the quoted gain (2.60 ± 1.18) belongs to the best of four settings; the others gained 0.96, 1.20 and 0.40. The appendix lists all four, Section 4.1 does not say that a choice was made.
  Selection alone can explain part of the drop to the gate blocks.
- **Fix:** add "the best of four settings".

### F8. Note: one citation covers more than its source says

- **Place:** `sections/02_methods.tex:53-54`, normalisation of value targets and advantages "follows the reference baselines" (Moon et al., Dedieu et al.).
- **Evidence:** in Dedieu et al. the moving average of the value targets is "similar to Moon et al. (2024)"; the standardised advantages are described there without that reference.
- **Fix:** cite Moon et al. for the value targets only, and Dedieu et al. for both.

### F9. Note: tuning effort of Z2 and Z4

- **Place:** `sections/02_methods.tex:154`.
- **Evidence:** the screen of about 30 configurations (TASK-027) was run around a GRU-TP whose settings were already fixed in TASK-025. It selected Z3, not Z2. The paragraph names both, and gives no budget for
  Z4, which appears only in 7.1 and 8.1.
- **Fix:** say which arm the screen selected, and point to 8.1 for Z4.

### F10. Note: two bibliography entries are not cited

- **Place:** `refs.bib`, `hafner2023dreamerv3` and `gallici2025pqn`.
- **Evidence:** no `\citep` or `\citet` in `sections/` uses them. Both resolve.
- **Fix:** remove or cite them.

### F11. Note: the code hash of the oldest runs needs CRLF line ends

- **Place:** `evidence/CONFORMANCE.md`, rows of TASK-024 and TASK-025.
- **Evidence:** 50 of the files checked here match their stored `code_sha256` only if the sources are hashed with CRLF line ends (Windows checkout). The script's comments say so, the tables do not.
- **Fix:** one sentence in the introduction of `CONFORMANCE.md`.

## What was checked

### 1. Numbers in the PDF

Text extracted with `pdftotext -layout`; metrics recomputed from the 22 stored achievement rates of each run, SE = sample SD / sqrt(n).

| Part | Values checked | Mismatches |
|---|---|---|
| Tables 4 to 12 and 14 to 23 | 2,312 | 0 |
| Prose | 121 | 0 |
| Data behind Figures 1 and 2 | 144 | 0 |
| **Total** | **2,577** | **0** |

"Met" columns, the "never unlocked" statements and the verdicts of the predictor study (W2 and X1 pass; W0, X0 and W1 do not) were recomputed as well and agree.
Compared by reading, outside the count: Tables 1, 2, 3 and 13, block dates in Tables 7 and 8, and integers in the prose such as run counts.

### 2. Claims against evidence

All sections were read against the result files and reports. Findings F2, F3, F4 and F7. No other problem was found:

- no oracle value is presented as a result of a method;
- the efficiency section is marked post hoc;
- the G1.2 failure and the earlier failed gate blocks are stated plainly;
- learned Dyna, replay at equal steps and all eight Q-learners are reported as below their controls, and they are;
- the image/symbolic difference is stated at the comparisons with the reference;
- the gates are not credited to the proposed architecture.

### 3. Block Z

| Gate | Arm | Value used, reward / score | Threshold | Verdict |
|---|---|---|---|---|
| G1.0 | Z1 | 47.10 / 16.68 (mean) | 90 % of 47.40 / 10.71 | met |
| G1.1 | Z2 | 48.47 / 17.44 (mean - 2 SE) | 47.40 / 10.71 | met |
| G1.2 | Z3 | 48.22 / 18.56 (mean - 2 SE) | 55.49 / 16.77 | **not met** (reward) |

- **Order:** pre-registration `0885e92` 2026-12-26 16:14 JST, amendment `52d584b` 16:52, run commit `f9158af4` 20:54, first kernel push 20:55 by the run log. The registered text was not changed afterwards.
- **Runs:** 50 of 50 from `f9158af4`, one code hash, clean tree, Tesla T4, craftax 1.7.0, 999,424 steps, evaluation seed = training seed + 382.
- **Configuration:** 50 of 50 equal the registered ones.
- **Seeds:** no other readable result under `docs/experiments` uses 192-201 or 574-583.
  - *Correction, 2026-12-27 (not by the auditor):* three files do: the reproduction reruns of Z1, Z2 and Z3 on seed 192 / 574, `results/REPRO/repro-f9158af-1227-004747/REPRO__Z{1,2,3}__s192.json`. They ran after block Z, are not
    results and replace nothing ([REPRODUCTION.md](REPRODUCTION.md), [CONFORMANCE.md](CONFORMANCE.md)).
- **Re-evaluation of the saved parameters:** the stored values equal the training-time values in 50 of 50 (reward, score, episode length, 22 rates). The evaluation itself was not repeated.

### 4. Conformance

`CONFORMANCE.md` has 158 rows with a verdict (118 pass, 40 fail). Re-checked: 36 pass rows, 0 disagreements.

- All 22 rows of TASK-048: 5 of block Z, 5 of E1, 12 of the reruns.
- 14 others: T024-G4, T025-GRUTP-A, T025-GRUTP-I, T025-TP1h-F, T026-R5, T027-J-LP, T027-J-GRUTP, T028-S5M, T043-RE2, T044-Fsimv3, T046-E2-r2, T046-E3-view-r4, T046-W1, T047-Q2.
- Each: required fields, clean tree, commit on origin/main, code hash, evaluator, seeds, metrics, 256 episodes, one lane and one craftax version, manifest entry.
- 38 of 38 rerun configurations equal those of the old files. The reruns come from two commits with the same code hash, as the paper says.

### 5. Manifest

| Check | Result |
|---|---|
| Result hashes | 466 of 466 |
| Parameter hashes against LFS oids | 102 of 102 |
| Commit, seed, role, protocol; commit on origin/main | 466 of 466 |
| Commands from job files (the five random rows and all others) | 164 of 164 equal exactly one job |
| Rebuilt commands, every flag against the stored settings | 302 of 302 (7,870 flags) |
| LFS objects on the remote | 466 of 466 result files, 334 of 334 files of the final run |

### 6. References

- Values, SEs and parameter counts of `MFRL_4M_reimpl` and `MFRL_best` agree between the paper, `MASTER_GUIDANCE.xml` and Dedieu et al., Table 1.
- 14 of 14 bibliography entries resolve (arXiv, DOI), with matching title, authors and year; 12 are cited. Findings F1, F8 and F10 are the exceptions on content.

### 7. Planted errors

Made in a scratch copy. The three planted errors asked for were all rejected; the additional variants show the limits.

| Planted error | Result |
|---|---|
| Typed decimal number | rejected |
| Conformance row of a used source set to fail | rejected |
| Hand-edited value in a generated macro | rejected |
| Source pointed at a failing row | rejected |
| Macro pointed at another passing arm, files not regenerated | rejected |
| The same, files regenerated | **accepted** (F6) |
| Typed integer | **accepted** (F6) |

### 8. Build

`make -C docs/Latex/phase1_interim` in a fresh clone of `e143a0e`, without LFS objects: success, 36 pages, clean `git status`, PDF byte-identical to the committed one (sha256 `1e518ccf...`).

## What could not be checked

- **The training itself.** No run was repeated. That the runs happened as recorded rests on hashes, commits, logs and stored parameters.
- **Kaggle's own records.** The time of the first push and the absence of other kernel versions rest on the run log and git.
- **Commit times.** Git dates are set by the committer; no outside time stamp was available.
- **The build image.** The build used the image already on this machine. Building it from the `Dockerfile` was not tested.
- **The other 82 pass rows and the 40 fail rows** of `CONFORMANCE.md` were not recomputed one by one. Their result files are covered by the manifest checks of point 5 where they pass.
- **Unrecorded runs.** Runs that were never committed cannot be seen from the repository.

## Resolution

TASK-048 d2, 2026-12-27; added after the audit, by an agent that is not the auditor. The text above is unchanged. **11 of 11 findings are fixed, none is open.** No result file was changed, no run was needed, and no gate
verdict or main claim moved. The commit is on the branch `t048/audit-fixes` ("TASK-048 d2: fix the 11 audit findings ..."; a rebase may give it another hash).

| Finding | Action | Commit |
|---|---|---|
| F1 | Fixed. Section 6 says that Table 1 of the cited paper reports training times on other hardware and that they cannot be compared with ours. No time is quoted, no ratio formed. Checked against arXiv HTML v3 | `469612e` |
| F2 | Fixed. Section 7.1, its table and Section 8.3 say that the project's report found prediction through the candidate token worse than Truck without the task, that the runs are unaudited and that no value is quoted. The 20 files were not audited | `469612e` |
| F3 | Fixed. Section 8.1 names the earlier claim that Truck beats the tuned GRU baseline and says that it does not count (P9) and is no longer upheld | `469612e` |
| F4 | Fixed. The lead sentence of the paragraph in Section 4.8 is now about the gain over the control; the open lane question is named there with a pointer to Section 8 | `469612e` |
| F5 | Fixed. All five parameter counts of Table 2 are read from the block Z files, Z0 included; the wrong sentence is gone. The four old counts did not change | `469612e` |
| F6 | Fixed. (a) `check_numbers.py` binds a macro name to its selection and arm, and a label Z0 to Z4 to that arm; the planted swap of the audit is now a test and is rejected. (b) Integers and number words before "percent", "points" or "seeds" are rejected unless `allow.json` lists the phrase for the file. What still passes (baseline of a difference, other nouns, a listed phrase used again) is stated in `numbers/README.md` | `469612e` |
| F7 | Fixed. Section 4.1 says "the best of four settings" and that this choice alone can explain part of the drop | `469612e` |
| F8 | Fixed. Moon et al. are cited for the value targets only, Dedieu et al. for both | `469612e` |
| F9 | Fixed. Section 2 says that the screen started from Z2 and selected Z3, and points to Section 8.1 for the tuning of Z4 | `469612e` |
| F10 | Fixed. Both entries are removed from `refs.bib` and `BIBLIOGRAPHY.md` | `469612e` |
| F11 | Fixed. One paragraph on CRLF line ends in the introduction of `CONFORMANCE.md` | `469612e` |

`L0.md` was compared with Section 8.4 again: both say that the check was not run and that the difference is unresolved, so nothing was changed there.
