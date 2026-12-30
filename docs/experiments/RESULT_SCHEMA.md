# Result-file schema v2

One format for the result files of roadmap runs. Reader and validator: `scripts/result_schema.py` (standard library only).
Stored files are never rewritten: older shapes are normalised in memory when read.

## Reading

`load_result(path)` returns a dict with every field below, plus `kind`; `.raw` is the JSON exactly as stored.

| `kind` | what | recognised by |
|---|---|---|
| `run` | per-seed result of one arm | `arm_key` and `per_seed` |
| `failure` | failed or interrupted run | `end_reason` and `model_id` |
| `legacy` | any other JSON (candidate, latency, reports) | otherwise |
| `lfs_pointer` | un-smudged Git-LFS pointer, content unknown (not an error) | first line `version https://git-lfs.github.com/spec/v1` |

A field the file does not store is `None`; no metric or provenance value is ever invented. An unreadable file raises `ValueError`.
`validate(d)` returns the names of the missing required fields (`[]` = complete). Failure records are checked against the
failure fields, everything else against the run fields. `gate_id` and `steps_completed` may be stored as null.

## Run fields

| field | meaning |
|---|---|
| `schema_version` | 2 when written by a current writer; inferred as 1 when not stored |
| `phase` | roadmap phase (default 1; set by `--phase` of `run_epa_mini.py`) |
| `gate_id` | roadmap gate, null when the run targets none |
| `protocol` | `EP-A`, `EP-A-tuning`, `diag-*`, `oracle-*`, ... |
| `role` | `final`, `tune`, `replication`, `diag` |
| `arm` | arm name as run (the MLflow registry matches on it) |
| `arm_key` | arm builder name |
| `arm_kwargs` | arm builder arguments |
| `config` | training configuration |
| `env_steps_total` | env steps of one training copy |
| `env_steps_auxiliary` | other counted env steps (P11) |
| `episode_limit` | episode limit of the environment |
| `evaluator` | description of the metric code |
| `evaluator_commit` | commit of the evaluator files |
| `git_commit` | commit of the code that ran |
| `observation` | input modality |
| `policy` | how the policy was evaluated |
| `seeds` | list of training seeds |
| `seed_convention` | `legacy` or `mlflow_v11` |
| `per_seed` | one row per seed (metrics, achievement rates, evaluation episodes) |
| `reward_pct_mean`, `reward_pct_se` | mean and SE over seeds (SE is NaN for one seed) |
| `score_pct_mean`, `score_pct_se` | same for the Crafter score |
| `params_total`, `params_deployed` | parameter counts |
| `tuning_budget` | tuning effort spent |
| `provenance` | `run_provenance()`: dirty flag, code hash, package versions, backend |
| `gate_eligible` | see below |

Extra stored keys (for example `allow_dirty`) are passed through. The Phase 5 pre-check arms (`--oracle-success`, `--commit-k`) add keys to `config` and to
each `per_seed` row (`succ_*`, `branch_match`, `eval_branch_steps`; `commit_*`, `decisions_per_env_step`, `acting_macs_rel`), defined in
`2026-12-28_phase5_prechecks/README.md`. The G5.2 screening arms (`--commit-k` with `--commit-check`) add further ones
(`commit_check`, `commit_f_target`, `commit_coin_*`; `train_*`, `chk_*`, `eval_harm_*`, `eval_accept0`), defined in `2026-12-30_phase5_g52_screening/README.md`, section 8 and amendment 2 (`chk_level`, `chk_level_curve`).
With `--oracle-success`, `env_steps_auxiliary` is the number of branched simulator steps in training. `kind` is set by the reader and replaces a stored key of
that name in the returned dict; `.raw` keeps the stored one.

## Failure fields

`model_id`, `end_reason` (`error`, `interrupted`, `oom`, `timeout`), `note`, `steps_completed`, `train_seed`, `test_seed`,
`timestamp`. Written by `mlflow_ingest.py --record-failure`, which also stores `phase`, `role`, `protocol` and `git_commit`.

## `gate_eligible` rule

A stored value is kept. When absent it is filled: **true only if `protocol == "EP-A"` and `role == "final"`**. It is false
for `EP-A-tuning`, `EP-A-P5-contested*`, `diag-*`, `oracle-*`, every tune or diag role, and every failure record. For an
`lfs_pointer` it is `None` (unknown). The flag only says the run is of the gating kind; the roadmap conditions (10 seeds,
step budget, 256 evaluation episodes, ...) are checked by `audit_phase1_results.py` and by the gate evaluation.

## Writers and consumers

- `run_epa_mini.py` writes `schema_version: 2` and `gate_eligible` in every record. Other writers do not yet, so their
  files read as version 1.
- `mlflow_ingest.py` and `audit_phase1_results.py` read through `load_result` and use `.raw`, so model ids, source keys and
  findings are the same as before. The MLflow `gate_eligible` tag is still derived from the protocol alone.
