#!/usr/bin/env python3
"""TASK-048 b12: the evaluation-only rerun of block Z (reeval_Z.json of scripts/eval_saved_params.py) against MANIFEST.csv.

Stops unless there is exactly one entry per manifest row, every evaluated parameter file has the manifest sha256 and every
"stored" value equals the manifest result file. Prints one markdown table row per arm. Standard library only.

  python3 scripts/paper/reeval_summary.py docs/experiments/2026-12-26_phase1_final/results/REPRO/t048-reeval-z/reeval_Z.json
"""
import csv
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MANIFEST = "docs/Latex/phase1_interim/evidence/MANIFEST.csv"


def main(path):
    with open(path, encoding="utf-8") as f:
        files = json.load(f)["files"]
    os.chdir(ROOT)
    with open(MANIFEST, newline="", encoding="utf-8") as f:
        rows = {os.path.basename(r["params_path"]): r for r in csv.DictReader(f) if "/results/Z/" in r["result_path"]}
    if sorted(x["params_file"] for x in files) != sorted(rows):
        sys.exit(f"{len(files)} evaluations for {len(rows)} manifest rows, or other file names")
    arms = {}
    for x in files:
        r = rows[x["params_file"]]
        with open(r["result_path"], "rb") as f:
            raw = f.read()
        old = json.loads(raw)["per_seed"][0]
        if x["params_sha256"] != r["params_sha256"] or hashlib.sha256(raw).hexdigest() != r["result_sha256"]:
            sys.exit(f"{x['params_file']}: hash differs from the manifest")
        if any(x["stored"][k] != old[k] for k in x["stored"]):
            sys.exit(f"{x['params_file']}: the compared stored values are not those of {r['result_path']}")
        arms.setdefault(r["arm"], []).append(x)
    print(f"{len(files)} of {len(rows)} parameter files evaluated, all sha256 equal to the manifest\n")
    print("| arm | runs | exact | largest abs. difference reward_pct | score_pct | one achievement rate (points) | episode length |")
    print("|---|---|---|---|---|---|---|")
    for arm, group in sorted(arms.items()):
        worst = [max(abs(x["difference"][k]) for x in group) for k in ("reward_pct", "score_pct")]
        rate = max(abs(d) for x in group for d in x["difference"]["achievement_rates_pct"])
        length = max(abs(x["difference"]["eval_mean_length"]) for x in group)
        print(f"| {arm} | {len(group)} | {sum(x['identical'] for x in group)} | {worst[0]:.4g} | {worst[1]:.4g} | {rate:.4g} | {length:.4g} |")


if __name__ == "__main__":
    main(sys.argv[1])
