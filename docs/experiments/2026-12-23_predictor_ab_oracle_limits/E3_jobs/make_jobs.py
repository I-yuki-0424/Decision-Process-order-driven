"""TASK-046 E3 job files: the E2 r2/r4 command lines plus the gate. 8 jobs per kernel, both gates and both ratios in each."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "E2_jobs"))
from make_jobs import job  # noqa: E402

RATIO = {"r2": 8192, "r4": 16384}


def e3(gate, ratio, seed):
    j = job(ratio, seed, 900)
    cmd = j["cmd"]
    for flag, value in (("--protocol", "oracle-diag-gate"), ("--tuning-budget", "TASK-046 E3, no tuning"),
                        ("--dyna-kwargs", json.dumps({"im_h": 1, "im_envs": RATIO[ratio], "im_gate": gate}))):
        cmd[cmd.index(flag) + 1] = value
    name = f"{gate}_{ratio}__s{seed}"
    return {**j, "name": name, "out": name + ".json"}


for kernel, seeds in (("t046-e3a", (7400, 7401)), ("t046-e3b", (7402, 7403))):
    with open(os.path.join(HERE, kernel + ".json"), "w") as f:
        json.dump([e3(g, r, s) for s in seeds for r in RATIO for g in ("adj", "view")], f, indent=1)
