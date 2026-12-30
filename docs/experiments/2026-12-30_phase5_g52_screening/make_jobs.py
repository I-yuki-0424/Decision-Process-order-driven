"""Write jobs/t052-{smoke,a,b}.json (format: scripts/kaggle_predab.py) from job Z2__s192 of t048-z-a.json, and check them.

Run from the repo root where the runner imports (jax): python docs/experiments/2026-12-30_phase5_g52_screening/make_jobs.py
"""
import json
import os
import sys

sys.path[:0] = [".", "scripts"]
import run_epa_mini  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
Z2_FILE = "docs/experiments/2026-12-26_phase1_final/jobs/t048-z-a.json"
BUDGET = "TASK-052: config of block Z arm Z2 (t048-z-a.json) unchanged, no tuning"
PROTOCOL = "diag-phase5-g52-screening"
ARMS = {"P0": (0, ""), "R2": (2, "random"), "L2": (2, "learned"), "R4": (4, "random"), "L4": (4, "learned")}   # (commit k, check)
F, COIN_UPDATES, COIN_SHARE = 0.52, 12, 0.1   # README.md sections 1 and 3.3
SEC = {"P0": 450, "R2": 800, "L2": 800, "R4": 900, "L4": 600}   # 1M-step runs: projection of SMOKE2.md, rounded up to 50 s
SMOKE_SEC = {arm: 480 if arm == "P0" else 900 for arm in ARMS}
SMOKE_STEPS = 100000
# what may differ from Z2 in P0 (parsed flag names)
CHANGED = {"seeds", "phase", "role", "protocol", "tuning_budget", "gate_id"}


def set_flag(cmd, flag, value):
    if flag in cmd:
        cmd[cmd.index(flag) + 1] = value
    else:
        cmd += [flag, value]


def command(z2, arm, seed, steps):
    cmd = list(z2)
    i = cmd.index("--gate-id")
    del cmd[i:i + 2]
    for flag, value in (("--seeds", str(seed)), ("--phase", "5"), ("--role", "diag"), ("--protocol", PROTOCOL),
                        ("--tuning-budget", BUDGET), ("--steps", str(steps))):
        set_flag(cmd, flag, value)
    k, check = ARMS[arm]
    if k:
        cmd += ["--commit-k", str(k), "--commit-check", check, "--commit-f", str(F), "--commit-coin-updates", str(COIN_UPDATES),
                "--commit-coin-share", str(COIN_SHARE)]
    return cmd


def parse(cmd):
    return vars(run_epa_mini.build_parser().parse_args(cmd[2:]))


def check(z2, job, arm, seed, steps):
    """Stop unless the parsed command is Z2 except for the listed flags."""
    ref, got = parse(z2), parse(job["cmd"])
    k, who = ARMS[arm]
    want = dict(ref, seeds=str(seed), phase=5, role="diag", protocol=PROTOCOL, tuning_budget=BUDGET, gate_id=None, steps=steps,
                commit_k=k, commit_check=who, commit_accept=None, commit_f=F if k else None,
                commit_coin_updates=COIN_UPDATES if k else None, commit_coin_share=COIN_SHARE if k else None)
    bad = sorted(x for x in got if got[x] != want[x])
    if steps != SMOKE_STEPS and ref["steps"] != steps:
        bad.append("steps (not Z2's)")
    if arm == "P0":
        bad += sorted(x for x in got if got[x] != ref[x] and x not in CHANGED | ({"steps"} if steps == SMOKE_STEPS else set()))
    if (got["eval_seed_offset"], got["save_params"]) != (382, "params"):
        bad.append("eval_seed_offset / save_params")
    if bad:
        raise SystemExit(f"{job['name']}: differs from the Z2 config in {bad}")


def make(z2, seeds, steps):
    jobs = []
    for seed in seeds:   # by seed, then P0, R2, L2, R4, L4: a kernel cut short leaves complete seeds first
        for arm in ARMS:
            name = f"{arm}__s{seed}"
            job = dict(name=name, cmd=command(z2, arm, seed, steps), out=name + ".json", sec=(SMOKE_SEC if steps == SMOKE_STEPS else SEC)[arm], env={})
            check(z2, job, arm, seed, steps)
            jobs.append(job)
    return jobs


def main(out_dir=os.path.join(HERE, "jobs")):
    with open(Z2_FILE, encoding="utf-8") as f:
        z2 = next(j["cmd"] for j in json.load(f) if j["name"] == "Z2__s192")
    os.makedirs(out_dir, exist_ok=True)
    for name, seeds, steps in (("t052-smoke", [8091], SMOKE_STEPS), ("t052-a", range(8100, 8105), 1000000),
                               ("t052-b", range(8105, 8110), 1000000)):
        jobs = make(z2, seeds, steps)
        with open(os.path.join(out_dir, name + ".json"), "w", encoding="utf-8") as f:
            json.dump(jobs, f, indent=1)
            f.write("\n")
        load = [0, 0]   # the kernel's two GPUs take the next job when free
        for j in jobs:
            load[load.index(min(load))] += j["sec"]
        print(f"{name}: {len(jobs)} jobs, expected seconds per GPU {load}")


if __name__ == "__main__":
    main()
