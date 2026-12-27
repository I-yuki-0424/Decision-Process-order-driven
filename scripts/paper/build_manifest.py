#!/usr/bin/env python3
"""TASK-048 b12: docs/Latex/phase1_interim/evidence/MANIFEST.csv, first version: the 50 block Z rows (standard library only).

Every value comes from a file: the command from the job file of the kernel that ran it, commit, role and protocol from the
result file, the hashes from the files (parameters: results/Z/SHA256SUMS, checked against the LFS pointer or the file).

  python3 scripts/paper/build_manifest.py
"""
import csv
import hashlib
import json
import os
import shlex
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = "docs/Latex/phase1_interim/evidence/MANIFEST.csv"
FINAL = "docs/experiments/2026-12-26_phase1_final"
JOBS = ("t048-z-a", "t048-z-b")
PARAMS = "output/phase1/final_t048/params"
LANE = "kaggle-t4"
COLUMNS = ("run_id", "arm", "seed", "role", "protocol", "lane", "commit", "command", "result_path", "result_sha256",
           "params_path", "params_sha256")


def read(path):
    with open(path, "rb") as f:
        return f.read()


def params_hash(path, listed):
    """The listed sha256, checked against what is in the checkout (an LFS pointer names it as its oid)."""
    raw = read(path)
    have = (raw.split(b"oid sha256:")[1].split()[0].decode() if raw.startswith(b"version https://git-lfs")
            else hashlib.sha256(raw).hexdigest())
    if have != listed:
        sys.exit(f"{path}: sha256 {have} differs from SHA256SUMS {listed}")
    return listed


def block_z():
    sums = dict(line.split()[::-1] for line in read(f"{FINAL}/results/Z/SHA256SUMS").decode().splitlines() if line)
    for kernel in JOBS:
        for job in json.loads(read(f"{FINAL}/jobs/{kernel}.json")):
            name = job["name"]
            arm, seed = name.split("__s")
            result = f"{FINAL}/results/Z/{job['out']}"
            raw = read(result)
            rec = json.loads(raw)
            if rec["seeds"] != [int(seed)]:
                sys.exit(f"{result}: seeds {rec['seeds']}, job {name}")
            params = f"{name}__params.pkl"
            yield dict(run_id=f"t048-{name}", arm=arm, seed=int(seed), role=rec["role"], protocol=rec["protocol"], lane=LANE,
                       commit=rec["git_commit"], command=shlex.join(job["cmd"]), result_path=result,
                       result_sha256=hashlib.sha256(raw).hexdigest(), params_path=f"{PARAMS}/{params}",
                       params_sha256=params_hash(f"{PARAMS}/{params}", sums[params]))


def main():
    os.chdir(ROOT)
    rows = sorted(block_z(), key=lambda r: (r["arm"], r["seed"]))
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()
