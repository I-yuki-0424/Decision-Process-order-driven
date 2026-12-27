#!/usr/bin/env python3
"""Helper of scripts/reproduce_phase1.sh (standard library only): manifest lookup, the Kaggle job file, the comparison.

  reproduce_run.py plan ARM SEED [ARM SEED ...]     one line per commit: <commit> <ARM:SEED,...>
  reproduce_run.py jobs PAIRS OUT.json              job file of scripts/kaggle_predab.py for one commit
  reproduce_run.py local ARM:SEED OUT.json PARAMDIR the recorded command, NUL separated, with the new output paths
  reproduce_run.py compare PAIRS DIR                REPRO__<arm>__s<seed>.json in DIR against the originals -> DIR/comparison.json
"""
import csv
import hashlib
import json
import os
import shlex
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EVIDENCE = os.path.join(ROOT, "docs/Latex/phase1_interim/evidence")
JOB_SECONDS = 950   # only decides whether kaggle_predab still starts a job before its 11 h limit


def manifest():
    with open(os.path.join(EVIDENCE, "MANIFEST.csv"), newline="", encoding="utf-8") as f:
        # block Z only: elsewhere (arm, seed) is not unique
        return {(r["arm"], r["seed"]): r for r in csv.DictReader(f) if "/results/Z/" in r["result_path"]}


def rows(pairs):
    table = manifest()
    keys = [tuple(p.split(":")) for p in pairs.split(",")]
    missing = [k for k in keys if k not in table]
    if missing:
        sys.exit(f"not in MANIFEST.csv: {missing}")
    return [table[k] for k in keys]


def name_of(r):
    return f"REPRO__{r['arm']}__s{r['seed']}"


def command(r, out, params_dir=None):
    """The recorded command with new output paths; nothing else changes."""
    cmd = shlex.split(r["command"])
    cmd[cmd.index("--out") + 1] = out
    if params_dir and "--save-params" in cmd:
        cmd[cmd.index("--save-params") + 1] = params_dir
    return cmd


def plan(args):
    if not args or len(args) % 2:
        sys.exit("need ARM SEED pairs")
    pairs = [f"{a}:{s}" for a, s in zip(args[::2], args[1::2])]
    by_commit = {}
    for pair, r in zip(pairs, rows(",".join(pairs))):
        by_commit.setdefault(r["commit"], []).append(pair)
    for commit, group in by_commit.items():
        print(commit, ",".join(group))


def jobs(pairs, out):
    with open(out, "w", encoding="utf-8") as f:
        json.dump([dict(name=name_of(r), cmd=command(r, "-"), out=name_of(r) + ".json", sec=JOB_SECONDS, env={})
                   for r in rows(pairs)], f, indent=1)


def spread_lines():
    with open(os.path.join(EVIDENCE, "SAME_SEED_REPEATS.csv"), newline="", encoding="utf-8") as f:
        table = list(csv.DictReader(f))
    groups = {}
    for r in table:
        label = f"same GPU model ({r['device']})" if r["scope"] == "same-gpu" else f"across GPU models ({r['device']})"
        groups.setdefault(label, []).append(r)
    for label, g in sorted(groups.items()):
        parts = []
        for m in ("reward_pct", "score_pct"):
            v = [float(r[m + "_range"]) for r in g]
            parts.append(f"{m} median {statistics.median(v):.2f}, max {max(v):.2f}")
        yield f"  {label}, {len(g)} repeated seeds: " + "; ".join(parts)


def compare(pairs, directory):
    out = []
    for r in rows(pairs):
        with open(os.path.join(ROOT, r["result_path"]), "rb") as f:
            raw = f.read()
        if hashlib.sha256(raw).hexdigest() != r["result_sha256"]:
            sys.exit(f"{r['result_path']} differs from the manifest hash")
        path = os.path.join(directory, name_of(r) + ".json")
        if not os.path.exists(path):
            sys.exit(f"no result {path}")
        with open(path, encoding="utf-8") as f:
            new = json.load(f)
        old = json.loads(raw)
        a, b = old["per_seed"][0], new["per_seed"][0]
        if (a["seed"], a["test_seed"], len(a["achievement_rates_pct"])) != (b["seed"], b["test_seed"], len(b["achievement_rates_pct"])):
            sys.exit(f"{path}: seed, test seed or number of achievements differ from the original")
        rates = [n - o for n, o in zip(b["achievement_rates_pct"], a["achievement_rates_pct"])]
        d = dict(run_id=r["run_id"], arm=r["arm"], seed=a["seed"], test_seed=a["test_seed"], commit=r["commit"],
                 rerun_commit=new["git_commit"], rerun_device=(new.get("provenance") or {}).get("device"),
                 original_file=r["result_path"], rerun_file=os.path.relpath(os.path.abspath(path), ROOT))
        for m in ("reward_pct", "score_pct"):
            d[m] = dict(original=a[m], rerun=b[m], difference=b[m] - a[m])
        d["achievement_rates_pct_difference"] = rates
        out.append(d)
        print(f"{r['arm']} seed {r['seed']}: " + ", ".join(
            f"{m} {d[m]['original']:.2f} -> {d[m]['rerun']:.2f} ({d[m]['difference']:+.2f})" for m in ("reward_pct", "score_pct")))
        print("  22 rates, rerun - original (points): " + " ".join(f"{x:+.1f}" for x in rates))
        print(f"  largest |rate difference| {max(map(abs, rates)):.2f}, rerun on {d['rerun_device']}")
    print("Same-seed spread of earlier repeats (max - min per seed; SAME_SEED_REPEATS.csv):")
    print("\n".join(spread_lines()))
    with open(os.path.join(directory, "comparison.json"), "w", encoding="utf-8") as f:
        json.dump(dict(kind="reproduction_comparison", runs=out), f, indent=1)
        f.write("\n")


def main():
    what, *a = sys.argv[1:]
    if what == "local":
        sys.stdout.write("\0".join(command(rows(a[0])[0], a[1], a[2])) + "\0")
    else:
        {"plan": lambda: plan(a), "jobs": lambda: jobs(*a), "compare": lambda: compare(*a)}[what]()


if __name__ == "__main__":
    main()
