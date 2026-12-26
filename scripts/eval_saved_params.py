"""Evaluate saved run_epa_mini.py policies again, without training, and compare with the stored result files.

  python scripts/eval_saved_params.py DIR/params/*__params.pkl --results DIR --out DIR/reeval.json
  On Kaggle (--kernel-source of the training kernel; its output is one bundle.tar.gz, which Kaggle may have unpacked), as a job command:
  python scripts/eval_saved_params.py '/kaggle/input/**/bundle.tar.gz' '/kaggle/input/**/*__params.pkl' --results /kaggle/input --out -

PARAMS: files, glob patterns (** = any depth) or .tar.gz bundles of kaggle_predab.py. From a bundle or pattern, files of other scripts
(predictors, trees, off-policy) are listed and skipped. The result file is found by name below --results (for a bundle: inside the bundle);
it must be of the same seed, test seed and git commit. The evaluation is Trainer.evaluate on the stored test_seed with 256 fresh envs.
--out gets, per file, the stored and the new reward_pct, score_pct, 22 achievement rates and episode length and new - stored. Numbers are
bit-identical only on the same backend and package versions; a difference is reported, not judged. No learner code runs.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import tarfile
import tempfile

sys.path.insert(0, ".")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from src.model.epa_policies import ARM_BUILDERS  # noqa: E402
from src.pipeline.epa_harness import PPOConfig, Trainer, run_provenance, write_json  # noqa: E402
from src.pipeline.saved_params import SUFFIX, load_params  # noqa: E402

SCALARS = ("reward_pct", "score_pct", "eval_mean_length")
RATES = "achievement_rates_pct"
POLICY_KEYS = {"arm_key", "arm_kwargs", "arm", "config", "seed", "test_seed", "params"}   # also in files written before TASK-048


def expand(patterns, tmp):
    """[(parameter file, directory of its results | None = --results, named explicitly)]"""
    found, seen = [], set()
    for pat in patterns:
        hits = [pat] if os.path.isfile(pat) else sorted(h for h in glob.glob(pat, recursive=True) if os.path.isfile(h))
        if not hits:
            print(f"no file matches {pat}")
        for h in hits:
            if os.path.realpath(h) in seen:
                continue
            seen.add(os.path.realpath(h))
            if h.endswith((".tar.gz", ".tar")):
                d = tempfile.mkdtemp(dir=tmp)
                with tarfile.open(h) as tf:
                    tf.extractall(d, filter="data")
                found += [(p, d, False) for p in sorted(glob.glob(d + "/**/*.pkl", recursive=True))]
            else:
                found.append((h, None, h == pat))
    return found


def result_name(path, saved):
    if "result_file" in saved:
        return saved["result_file"]
    base, old = os.path.basename(path), f"__s{saved['seed']}.pkl"   # before TASK-048: <out basename>__s<seed>.pkl
    if base.endswith(old):
        return base[:-len(old)] + ".json"
    return base.removesuffix(SUFFIX) + ".json"


def stored_row(path, saved, root):
    """(result file, its per_seed row) of these parameters."""
    name = result_name(path, saved)
    files = sorted(glob.glob(os.path.join(glob.escape(root), "**", glob.escape(name)), recursive=True))
    hits, digests = [], set()
    for f in files:
        with open(f, "rb") as fh:
            raw = fh.read()
        rec = json.loads(raw)
        rows = [r for r in rec.get("per_seed", []) if r["seed"] == saved["seed"] and r["test_seed"] == saved["test_seed"]]
        if rows and rec["git_commit"] == saved["provenance"]["git_commit"] and hashlib.sha256(raw).digest() not in digests:
            digests.add(hashlib.sha256(raw).digest())
            hits.append((f, rows[0]))
    if len(hits) != 1:
        raise SystemExit(f"{path}: {len(hits)} result files {name} of this seed, test seed and commit below {root} (same name: {files})")
    return hits[0]


def compare(old, new):
    pick = lambda r: dict({k: r[k] for k in SCALARS}, **{RATES: list(r[RATES])})   # rates: one entry per achievement, in env order
    old, new = pick(old), pick(new)
    if len(old[RATES]) != len(new[RATES]):
        raise SystemExit("the stored result has another number of achievements")
    diff = dict({k: new[k] - old[k] for k in SCALARS}, **{RATES: [n - o for n, o in zip(new[RATES], old[RATES])]})
    worst = max(abs(d) for d in [*(diff[k] for k in SCALARS), *diff[RATES]])
    return dict(stored=old, evaluated=new, difference=diff, max_abs_difference=worst, identical=old == new)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("params", nargs="+", metavar="PARAMS")
    ap.add_argument("--results", required=True, help="directory with the result JSONs of these runs (searched recursively)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-envs", type=int, default=256, help="must equal the stored eval_episodes")
    a = ap.parse_args(argv)
    prov = run_provenance(extra_files=[os.path.relpath(__file__)])
    with tempfile.TemporaryDirectory() as tmp:
        todo, skipped = [], []
        for path, root, explicit in expand(a.params, tmp):   # everything is matched before the first evaluation
            saved = load_params(path)
            if not POLICY_KEYS <= set(saved):
                if explicit:
                    raise SystemExit(f"{path} is not a run_epa_mini.py parameter file")
                print(f"skipped, not a run_epa_mini.py policy: {path}")
                skipped.append(os.path.basename(path))
                continue
            result, row = stored_row(path, saved, root or a.results)
            if row["eval_episodes"] != a.eval_envs:
                raise SystemExit(f"{result}: evaluated on {row['eval_episodes']} envs, not {a.eval_envs}")
            todo.append((path, result, row))
        if not todo:
            raise SystemExit("no parameter file to evaluate")
        done, trainers = [], {}
        for path, result, row in todo:
            saved = load_params(path)
            key = json.dumps([saved["arm_key"], saved["arm_kwargs"], saved["config"]], sort_keys=True)
            if key not in trainers:   # seeds of one arm share the compiled evaluator
                arm = ARM_BUILDERS[saved["arm_key"]](**saved["arm_kwargs"])
                trainers[key] = Trainer(arm, PPOConfig(**saved["config"]))
            tr = trainers[key]
            if tr.arm.name != saved["arm"]:
                raise SystemExit(f"arm mismatch: rebuilt {tr.arm.name}, saved {saved['arm']}")
            ev = tr.evaluate(jax.tree_util.tree_map(jnp.asarray, saved["params"]), saved["test_seed"], a.eval_envs)
            with open(path, "rb") as f:
                sha = hashlib.file_digest(f, "sha256").hexdigest()
            done.append(dict(params_file=os.path.basename(path), params_sha256=sha, result_file=os.path.basename(result), arm=saved["arm"],
                             seed=saved["seed"], test_seed=saved["test_seed"], training_provenance=saved["provenance"], **compare(row, ev)))
            d = done[-1]
            print(f"{d['params_file']}: reward_pct {row['reward_pct']:.2f} -> {ev['reward_pct']:.2f}, score_pct {row['score_pct']:.2f} -> "
                  f"{ev['score_pct']:.2f}, max |difference| {d['max_abs_difference']:.3g}, identical={d['identical']}", flush=True)
            write_json(a.out, dict(kind="saved_params_reevaluation", eval_envs=a.eval_envs, files_expected=len(todo), files=done,
                                   all_identical=all(x["identical"] for x in done), skipped=skipped, provenance=prov))
    print(f"DONE {len(done)} files, {sum(x['identical'] for x in done)} identical -> {a.out}")


if __name__ == "__main__":
    main()
