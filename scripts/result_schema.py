"""One schema for result files: normalising reader and validator (docs/experiments/RESULT_SCHEMA.md). Standard library only.

Stored files are never rewritten. `load_result(path)` reads any of them into one shape:
  kind            run      per-seed result of one arm (has `arm_key` and `per_seed`)
                  failure  failure/interruption record (has `model_id` and `end_reason`)
                  legacy   any other JSON (candidate, latency, reports, ...)
                  lfs_pointer  un-smudged Git-LFS pointer: nothing is known about the content; not an error
  schema_version  the stored value, else 1 (= inferred)
Every field of FIELDS is a key of the returned dict (failure records also get FAILURE_FIELDS); a field the file does not
store is None, never an invented value. The one filled field is `gate_eligible` (see gate_eligible()).
`.raw` is the parsed JSON exactly as stored (None for a pointer), for consumers that tell "absent" from "null".
Unreadable files raise ValueError (UnicodeDecodeError is a subclass), as json.load does.
"""
import json

SCHEMA_VERSION = 2
LFS_MAGIC = b"version https://git-lfs.github.com/spec/v1"
FIELDS = ("schema_version", "phase", "gate_id", "protocol", "role", "arm", "arm_key", "arm_kwargs", "config",
          "env_steps_total", "env_steps_auxiliary", "episode_limit", "evaluator", "evaluator_commit", "git_commit",
          "observation", "policy", "seeds", "seed_convention", "per_seed", "reward_pct_mean", "reward_pct_se",
          "score_pct_mean", "score_pct_se", "params_total", "params_deployed", "tuning_budget", "provenance", "gate_eligible")
FAILURE_FIELDS = ("model_id", "end_reason", "note", "steps_completed", "train_seed", "test_seed", "timestamp")
NULLABLE = ("gate_id", "steps_completed")   # the key must be stored, but null is a legitimate value


class Result(dict):
    """Canonical dict of one file; `.raw` keeps the stored JSON."""

    def __init__(self, fields, raw):
        super().__init__(fields)
        self.raw = raw


def gate_eligible(protocol, role):
    """True only for a final EP-A run. EP-A-tuning, EP-A-P5-contested*, diag-*, oracle-* and tune/diag roles are all False."""
    return protocol == "EP-A" and role == "final"


def _kind(data):
    if isinstance(data, dict):
        if "arm_key" in data and "per_seed" in data:
            return "run"
        if "end_reason" in data and "model_id" in data:
            return "failure"
    return "legacy"


def normalise(data):
    """Canonical form of an already parsed JSON value."""
    kind = _kind(data)
    out = dict.fromkeys(FIELDS + FAILURE_FIELDS if kind == "failure" else FIELDS)
    if isinstance(data, dict):
        out.update(data)
    if out["gate_eligible"] is None:   # a stored value wins; a failure record never counts
        out["gate_eligible"] = kind != "failure" and gate_eligible(out["protocol"], out["role"])
    if out["schema_version"] is None:
        out["schema_version"] = 1
    out["kind"] = kind
    return Result(out, data)


def load_result(path):
    with open(path, "rb") as f:
        blob = f.read()
    if blob.startswith(LFS_MAGIC):
        return Result(dict(dict.fromkeys(FIELDS), kind="lfs_pointer"), None)
    return normalise(json.loads(blob.decode("utf-8")))


def validate(d):
    """Names of the required fields that are missing from `d` (a stored record or a load_result() value); [] = complete.
    Failure records are checked against FAILURE_FIELDS, everything else against FIELDS. On a load_result() value the
    inferred `schema_version` and the filled `gate_eligible` count as present."""
    if isinstance(d, Result):
        kind, stored = d["kind"], d.raw if isinstance(d.raw, dict) else {}
    else:
        kind, stored = _kind(d), d
    required = FAILURE_FIELDS if kind == "failure" else FIELDS
    return [f for f in required if (f not in stored if f in NULLABLE else d.get(f) is None)]
