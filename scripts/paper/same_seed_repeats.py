#!/usr/bin/env python3
"""TASK-048 b12: every same-seed repeat found in the stored result files -> one CSV row per group (standard library only).

A group is: arm_key, arm_kwargs, config (executed env steps instead of the requested total_steps; options that an older file
does not store are filled with their switched-off value), Dyna mode, seed and test seed. Each group is written for one GPU model
(scope "same-gpu") and, when its runs used more than one GPU model, once more over all of them (scope "across-gpus"). Two files are the same
run when reward_pct, score_pct and train_seconds are equal (copies and derived records); those count once. A group with two
or more runs is a repeat. The runs may be at different commits. Reproductions (results/REPRO) are not read. It stops if a
result file is still an LFS pointer (git lfs pull -I 'output/phase1/**/*.json').

  python3 scripts/paper/same_seed_repeats.py          # writes docs/Latex/phase1_interim/evidence/SAME_SEED_REPEATS.csv
"""
import csv
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from result_schema import load_result  # noqa: E402

OUT = "docs/Latex/phase1_interim/evidence/SAME_SEED_REPEATS.csv"
OFF = dict(value_norm=0.0, adv_norm="minibatch", warmup=0.0, remat=False, ent_final=-1.0,
           lr_sched="linear", lr_knee=0.25, lr_knee_frac=0.3, rew_small=1.0)   # as in 2026-12-26_phase1_final/make_jobs.py
ADDED = ("total_steps", "dyna_kwargs", "imagined_steps_total", "model_params")
COLUMNS = ("scope", "arm", "seed", "test_seed", "device", "runs", "reward_pct_range", "score_pct_range", "reward_pct_values",
           "score_pct_values", "files")


def groups():
    """(key without device) -> {(reward, score, train_seconds): (path, arm, device)}"""
    found = {}
    files = glob.glob("docs/experiments/**/*.json", recursive=True) + glob.glob("output/phase1/**/*.json", recursive=True)
    for path in sorted(files):   # docs/ first: the plain copy names a run that output/ holds too
        if "/results/REPRO/" in path:
            continue
        try:
            r = load_result(path)
        except ValueError:
            continue
        if r["kind"] == "lfs_pointer":
            sys.exit(f"{path} is an LFS pointer: git lfs pull -I 'output/phase1/**/*.json'")
        if r["kind"] != "run" or not r["per_seed"] or not r["config"]:
            continue
        cfg = {**OFF, **{k: v for k, v in r["config"].items() if k not in ADDED}}
        for row in r["per_seed"]:
            if "reward_pct" not in row or "test_seed" not in row:
                continue
            key = (r["arm_key"], json.dumps(r["arm_kwargs"], sort_keys=True), json.dumps(cfg, sort_keys=True),
                   json.dumps(r["config"].get("dyna_kwargs"), sort_keys=True), r["env_steps_total"], row["seed"], row["test_seed"])
            run = (row["reward_pct"], row["score_pct"], row.get("train_seconds"))
            found.setdefault(key, {}).setdefault(run, (path, r["arm"], (r["provenance"] or {}).get("device") or "unknown"))
    return found


def main():
    os.chdir(ROOT)
    rows = []
    for key, runs in groups().items():
        devices = sorted({v[2] for v in runs.values()})
        subsets = [("same-gpu", {k: v for k, v in runs.items() if v[2] == d}) for d in devices]
        if len(devices) > 1:
            subsets.append(("across-gpus", runs))
        for scope, sub in subsets:
            if len(sub) < 2:
                continue
            rewards, scores = [k[0] for k in sub], [k[1] for k in sub]
            rows.append(dict(scope=scope, arm=min((v[1] for v in sub.values()), key=len), seed=key[5], test_seed=key[6],
                             device="; ".join(sorted({v[2] for v in sub.values()})), runs=len(sub),
                             reward_pct_range=f"{max(rewards) - min(rewards):.4f}", score_pct_range=f"{max(scores) - min(scores):.4f}",
                             reward_pct_values=" ".join(f"{v:.4f}" for v in rewards),
                             score_pct_values=" ".join(f"{v:.4f}" for v in scores), files=" ".join(v[0] for v in sub.values())))
    rows.sort(key=lambda r: (r["scope"], r["arm"], r["seed"], r["device"]))
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} same-seed groups -> {OUT}")


if __name__ == "__main__":
    main()
