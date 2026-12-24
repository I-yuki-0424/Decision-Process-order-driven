import json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "E2_jobs"))
from make_jobs import job   # noqa: E402  same base flags as E2 (C0), plus the TASK-041 F_model_sim factorial flags


def e5(cell, seed):
    j = job("C0", seed, 900)
    cmd = j["cmd"][:j["cmd"].index("--protocol")] + ["--dyna", "hybrid", "--protocol", "oracle-diag-factorial", "--role", "diag", "--dyna-kwargs",
                                                      json.dumps({"wm_version": 2, "wm_steps": 16, "im_h": 1, "im_envs": 4096,
                                                                  "hybrid_obs": cell, "hybrid_rew": "sim"}), "--out", "-"]
    cmd[cmd.index("--tuning-budget") + 1] = "TASK-046 E5, no tuning"
    return {"name": f"{cell}__s{seed}", "cmd": cmd, "out": f"{cell}__s{seed}.json", "sec": j["sec"], "env": {}}


if __name__ == "__main__":
    for kernel, seed in (("t046-e5a", 7400), ("t046-e5b", 7401)):   # one kernel per seed: both cells run side by side
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), kernel + ".json"), "w") as f:
            json.dump([e5(c, seed) for c in ("simvec", "simmap")], f, indent=1)
