"""Write jobs/t051-{smoke,a,b}.json (format: scripts/kaggle_predab.py) from job Z2__s192 of t048-z-a.json, and check them.

Run from the repo root where the runner imports (jax): python docs/experiments/2026-12-28_phase5_prechecks/make_jobs.py
"""
import json
import os
import sys

sys.path[:0] = [".", "scripts"]
import run_epa_mini  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
Z2_FILE = "docs/experiments/2026-12-26_phase1_final/jobs/t048-z-a.json"
BUDGET = "TASK-051: config of block Z arm Z2 (t048-z-a.json) unchanged, no tuning"
ARMS = {"P0": [], "P1": ["--oracle-success"], "P2": ["--commit-k", "2"], "P4": ["--commit-k", "4"]}
SEC = {"P0": 450, "P1": 1050, "P2": 650, "P4": 450}   # 1M-step runs: the projection of SMOKE.md, rounded up
SMOKE_SEC = {"P0": 480, "P1": 900, "P2": 900, "P4": 900}   # as the smoke kernel was built
SMOKE_STEPS = 100000
# what may differ from Z2 in P0 (parsed flag names)
CHANGED = {"seeds", "phase", "role", "protocol", "tuning_budget", "gate_id"}


def protocol(arm):
    return ("oracle-" if arm == "P1" else "") + "diag-phase5-precheck"


def set_flag(cmd, flag, value):
    if flag in cmd:
        cmd[cmd.index(flag) + 1] = value
    else:
        cmd += [flag, value]


def command(z2, arm, seed, steps):
    cmd = list(z2)
    i = cmd.index("--gate-id")
    del cmd[i:i + 2]
    for flag, value in (("--seeds", str(seed)), ("--phase", "5"), ("--role", "diag"), ("--protocol", protocol(arm)),
                        ("--tuning-budget", BUDGET), ("--steps", str(steps))):
        set_flag(cmd, flag, value)
    return cmd + ARMS[arm]


def parse(cmd):
    return vars(run_epa_mini.build_parser().parse_args(cmd[2:]))


def check(z2, job, arm, seed, steps):
    """Stop unless the parsed command is Z2 except for the listed flags."""
    ref, got = parse(z2), parse(job["cmd"])
    want = dict(ref, seeds=str(seed), phase=5, role="diag", protocol=protocol(arm), tuning_budget=BUDGET, gate_id=None, steps=steps,
                oracle_success=arm == "P1", commit_k={"P2": 2, "P4": 4}.get(arm, 0), commit_accept=None)
    bad = sorted(k for k in got if got[k] != want[k])
    if steps != SMOKE_STEPS and ref["steps"] != steps:
        bad.append("steps (not Z2's)")
    if arm == "P0":
        bad += sorted(k for k in got if got[k] != ref[k] and k not in CHANGED | ({"steps"} if steps == SMOKE_STEPS else set()))
    if bad:
        raise SystemExit(f"{job['name']}: differs from the Z2 config in {bad}")


def make(z2, seeds, steps):
    jobs = []
    for seed in seeds:   # by seed, then P0, P1, P2, P4: a kernel cut short leaves complete seeds first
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
    for name, seeds, steps in (("t051-smoke", [8090], SMOKE_STEPS), ("t051-a", range(8000, 8005), 1000000),
                               ("t051-b", range(8005, 8010), 1000000)):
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
