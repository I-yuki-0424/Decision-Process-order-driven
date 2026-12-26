"""Writes the Kaggle job files of TASK-20261226-048 (README.md here). Standard library only; format: scripts/kaggle_predab.py.

  python3 docs/experiments/2026-12-26_phase1_final/make_jobs.py               # t048-smoke, t048-z-a, t048-z-b, t048-e1log, t048-r1, t048-r2
  python3 docs/experiments/2026-12-26_phase1_final/make_jobs.py --after-logs  # t048-e1w, t048-e1x-s<seed>; needs results/E1/translog__s740{2,3}.json

Block Z: arm, arm_kwargs and config come from a stored result file (SOURCES), never from this text. Every command is parsed
back with the flags, defaults and PPOConfig(...) call of scripts/run_epa_mini.py, and the result must equal the stored config.
A config key that is missing in an old file must have the value that switches the later option off (OFF).
Reruns (RERUNS, README amendment 1): everything of a command comes from the original result file of the same arm and seed.
"""
import argparse
import ast
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))
HERE = "docs/experiments/2026-12-26_phase1_final"
E1_OLD = "docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E1"
FINAL_J = "docs/experiments/2026-10-22_sample_efficiency/results/finalJ"
RUNNER = "scripts/run_epa_mini.py"

SOURCES = {   # arm: (stored result file, gate id, expected seconds per 1M run on a T4)
    "Z0": ("output/phase1/final_1000k_t020/ppo_gru__s42.json", None, 480),
    "Z1": ("output/phase1/push_t025/finalH/G4__s152.json", "G1.0", 480),
    "Z2": (f"{FINAL_J}/G4TP1__s172.json", "G1.1", 480),
    "Z3": (f"{FINAL_J}/G_lp1__s172.json", "G1.2", 600),
    "Z4": ("output/phase1/push_t025/finalI/TP1h__s162.json", None, 950),
}
OFF = dict(value_norm=0.0, adv_norm="minibatch", warmup=0.0, remat=False, ent_final=-1.0,   # options added after some source files
           lr_sched="linear", lr_knee=0.25, lr_knee_frac=0.3, rew_small=1.0)
SMOKE_SEED = 7600
Z_KERNELS = {"t048-z-a": range(192, 197), "t048-z-b": range(197, 202)}
E1_SEEDS = (7400, 7401, 7402, 7403)
E1_NEW = (7402, 7403)
T041 = "docs/experiments/2026-11-25_dyna_g12/results"
T044 = "docs/experiments/2026-12-22_reward_memory/results"
S4, S2 = (7100, 7101, 7102, 7103), (7100, 7101)
RERUNS = {   # kernel: {arm: (directory of the original files, seeds)}
    "t048-r1": {"C0": (f"{T041}/S1", S4), "L1": (f"{T041}/S1", S4), "L2": (f"{T041}/S2", S4), "L3": (f"{T041}/S3", S4), "L4": (f"{T041}/S4", S4)},
    "t048-r2": {"O1": (f"{T041}/S1", S4), "O2": (f"{T041}/S2", S4), "F_sim_sim": (f"{T041}/F", S2), "F_sim_model": (f"{T041}/F", S2),
                "F_model_sim": (f"{T041}/F", S2), "F_model_model": (f"{T041}/F", S2), "F_sim_modelv3": (T044, S2)},
}
DYNA_KEYS = ("dyna", "dyna_kwargs", "imagined_steps_total", "model_params")   # what the runner adds to the config of a --dyna run


def load(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if text.startswith("version https://git-lfs"):
        sys.exit(f"{path} is an LFS pointer: git lfs pull --include '{path}'")
    return json.loads(text)


# --- the runner's own view of a command -------------------------------------------------------------------------------
def tree_of(path):
    with open(path, encoding="utf-8") as f:
        return ast.parse(f.read())


def runner_flags(path):
    """{flag: (dest, type name or None, default, is store_true)} of every add_argument call of a script."""
    flags = {}
    for n in ast.walk(tree_of(path)):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument":
            kw = {k.arg: k.value for k in n.keywords}
            flag = ast.literal_eval(n.args[0])
            store = "action" in kw and ast.literal_eval(kw["action"]) == "store_true"
            # a computed default (run_predictor_trees.py) is not a literal; only run_epa_mini.py's defaults are read
            literal = "default" in kw and not isinstance(kw["default"], ast.Call)
            default = False if store else ast.literal_eval(kw["default"]) if literal else None
            flags[flag] = (flag.lstrip("-").replace("-", "_"), getattr(kw.get("type"), "id", None), default, store)
    return flags


def parse(cmd):
    flags = runner_flags(cmd[1])
    args = {dest: default for dest, _, default, _ in flags.values()}
    rest = list(cmd[2:])
    while rest:
        dest, typ, _, store = flags[rest.pop(0)]
        args[dest] = True if store else {"int": int, "float": float, None: str}[typ](rest.pop(0))
    return args


def config_of(cmd):
    """The PPOConfig that scripts/run_epa_mini.py builds from this command."""
    args = parse(cmd)
    cls = next(n for n in tree_of("src/pipeline/epa_harness.py").body if isinstance(n, ast.ClassDef) and n.name == "PPOConfig")
    cfg = {f.target.id: ast.literal_eval(f.value) for f in cls.body if isinstance(f, ast.AnnAssign)}
    call = next(n for n in ast.walk(tree_of(RUNNER)) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "PPOConfig")
    cfg.update({k.arg: args[k.value.attr] for k in call.keywords})
    return cfg


def check(cmd, src, steps):
    """The command trains exactly the stored recipe: same arm, kwargs and config, options unknown to the old file off."""
    args, cfg = parse(cmd), config_of(cmd)
    want = {**OFF, **src["config"], "total_steps": steps}
    assert cfg == want, {k: (cfg.get(k), want.get(k)) for k in {**cfg, **want} if cfg.get(k) != want.get(k)}
    assert args["arm"] == src["arm_key"] and json.loads(args["arm_kwargs"]) == src["arm_kwargs"]
    assert not args["dyna"] and not args["replay_k"] and not args["eval_at"] and not args["allow_dirty"]
    assert args["eval_envs"] == 256 == src["per_seed"][0]["eval_episodes"]


def recipe_cmd(src, seed, cfg):
    """Arm, arm_kwargs, seed and every PPOConfig value as flags."""
    dest_flag = {dest: flag for flag, (dest, *_) in runner_flags(RUNNER).items()}
    names = dict(total_steps="steps")
    cmd = ["python", RUNNER, "--arm", src["arm_key"], "--arm-kwargs", json.dumps(src["arm_kwargs"]), "--seeds", str(seed)]
    for key, value in cfg.items():
        if key == "anneal_lr":   # no flag; the checks compare it with the PPOConfig default
            continue
        flag = dest_flag[names.get(key, key)]
        cmd += ([flag] if value else []) if isinstance(value, bool) else [flag, str(value)]
    return cmd


# --- block Z and its smoke --------------------------------------------------------------------------------------------
def z_job(arm, seed, smoke=False):
    path, gate, sec = SOURCES[arm]
    src = load(path)
    steps = 100_000 if smoke else src["config"]["total_steps"]
    cfg = {**OFF, **src["config"], "total_steps": steps}
    cmd = recipe_cmd(src, seed, cfg)
    cmd += ["--role", "tune", "--protocol", "EP-A-mini"] if smoke else ["--role", "final", "--protocol", "EP-A"]
    if gate and not smoke:
        cmd += ["--gate-id", gate]
    cmd += ["--eval-envs", "256", "--eval-seed-offset", "382", "--seed-convention", "mlflow_v11", "--save-params", "params",
            "--tuning-budget", f"{src['tuning_budget']} | TASK-048: config of {path} unchanged, no new tuning",
            "--log-every", "20", "--out", "-"]
    check(cmd, src, steps)
    name = f"{arm}__s{seed}"
    return dict(name=name, cmd=cmd, out=f"{name}.json", sec=400 if smoke else sec, env={})


# --- reruns of non-conforming secondary results (README amendment 1) ---------------------------------------------------
def check_rerun(cmd, src, seed):
    """The command repeats the original run: no OFF defaults here, every value is stored in the original file."""
    args, stored = parse(cmd), src["config"]
    dyna = {k: stored[k] for k in DYNA_KEYS if k in stored}
    want = {k: v for k, v in stored.items() if k not in DYNA_KEYS}
    cfg, row = config_of(cmd), src["per_seed"][0]
    assert cfg == want, {k: (cfg.get(k), want.get(k)) for k in {**cfg, **want} if cfg.get(k) != want.get(k)}
    assert args["arm"] == src["arm_key"] and json.loads(args["arm_kwargs"]) == src["arm_kwargs"]
    assert args["dyna"] == dyna.get("dyna", "") and json.loads(args["dyna_kwargs"]) == dyna.get("dyna_kwargs", {})
    assert [int(args["seeds"])] == src["seeds"] == [row["seed"]] == [seed] and len(src["per_seed"]) == 1
    assert args["eval_envs"] == row["eval_episodes"] and seed + args["eval_seed_offset"] == row["test_seed"]
    assert (args["role"], args["protocol"], args["seed_convention"]) == (src["role"], src["protocol"], src["seed_convention"])
    assert src["role"] == "tune" and src["gate_id"] is None and args["gate_id"] is None   # never gate evidence
    assert ("oracle" in args["protocol"]) == (args["dyna"] in ("oracle", "hybrid"))
    assert cfg["rew_small"] == 1.0 and not args["replay_k"] and not args["eval_at"] and not args["allow_dirty"]


def rerun_job(arm, folder, seed):
    name = f"{arm}__s{seed}"
    path = f"{folder}/{name}.json"
    src = load(path)
    cfg = {k: v for k, v in src["config"].items() if k not in DYNA_KEYS}
    cmd = recipe_cmd(src, seed, cfg)
    if "dyna" in src["config"]:
        cmd += ["--dyna", src["config"]["dyna"], "--dyna-kwargs", json.dumps(src["config"]["dyna_kwargs"])]
    row = src["per_seed"][0]
    cmd += ["--role", src["role"], "--protocol", src["protocol"], "--eval-envs", str(row["eval_episodes"]),
            "--eval-seed-offset", str(row["test_seed"] - seed), "--seed-convention", src["seed_convention"], "--save-params", "params",
            "--tuning-budget", f"{src['tuning_budget']} | TASK-048: rerun of {path}, config unchanged, no new tuning",
            "--log-every", "20", "--out", "-"]
    check_rerun(cmd, src, seed)
    return dict(name=name, cmd=cmd, out=f"{name}.json", sec=950 if "dyna" in src["config"] else 450, env={})


# --- E1 extension -----------------------------------------------------------------------------------------------------
def log_job(seed):
    job = next(j for j in load(f"{E1_OLD}/jobs.json") if j["name"] == "translog__s7400")
    job = json.loads(json.dumps(job).replace("7400", str(seed)))
    job["cmd"] = job["cmd"][:-2] + ["--save-params", "params"] + job["cmd"][-2:]
    return dict(job, env={})


def record_env(seed):
    path = f"{HERE if seed in E1_NEW else os.path.dirname(os.path.dirname(E1_OLD))}/results/E1/translog__s{seed}.json"
    if not os.path.exists(path):
        sys.exit(f"{path} is missing: fetch kernel t048-e1log first")
    rec = load(path)
    assert rec["seeds"] == [seed] and rec["protocol"] == "diag-translog" and rec["env_steps_total"] == 999_424, path
    return {"DPOD_POLICY_RECORD": json.dumps(rec, separators=(",", ":"))}


def w_job(arm, seed):
    cmd = {"W0": ["python", "scripts/run_predictor_v3.py", "--arm", "W0", "--seed", str(seed), "--log", "kaggle"],
           "W2": ["python", "scripts/run_predictor_tok.py", "--seed", str(seed), "--ckpt", f"/kaggle/working/W2__s{seed}.ckpt"]}[arm]
    name = f"{arm}__s{seed}"
    return dict(name=name, cmd=cmd + ["--save-params", "params", "--out", "-"], out=f"{name}.json", sec={"W0": 600, "W2": 12600}[arm],
                env=record_env(seed))


def tree_job(arm, seed):
    name = f"{arm}__s{seed}"
    return dict(name=name, cmd=["python", "scripts/run_predictor_trees.py", "--seed", str(seed), "--arms", arm, "--rounds", "200", "--threads", "3",
                                "--save-params", "params", "--out-dir", "trees"],
                outs=[f"trees/{name}.json"], sec=13200, env=record_env(seed))


def write(kernel, jobs):
    for script in sorted({j["cmd"][1] for j in jobs}):
        used = {c for j in jobs if j["cmd"][1] == script for c in j["cmd"] if c.startswith("--")}
        missing = used - set(runner_flags(script))
        if missing:
            print(f"WARNING {kernel}: {script} does not know {sorted(missing)} yet; do not build this kernel", file=sys.stderr)
    path = f"{HERE}/jobs/{kernel}.json"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(jobs, f, indent=1)
        f.write("\n")
    print(f"{path}: {len(jobs)} jobs, {sum(j['sec'] for j in jobs)} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--after-logs", action="store_true", help="write the W0, W2 and tree jobs; needs the fetched records of t048-e1log")
    a = ap.parse_args()
    os.chdir(ROOT)
    if a.after_logs:
        write("t048-e1w", [w_job(arm, s) for arm in ("W0", "W2") for s in E1_NEW])
        for s in E1_SEEDS:
            write(f"t048-e1x-s{s}", [tree_job(arm, s) for arm in ("X0", "X1")])
        return
    for kernel, arms in RERUNS.items():   # by seed first, so that a kernel cut short leaves complete seeds
        write(kernel, [rerun_job(arm, folder, s) for s in S4 for arm, (folder, seeds) in arms.items() if s in seeds])
    write("t048-smoke", [z_job(arm, SMOKE_SEED, smoke=True) for arm in SOURCES])
    for kernel, seeds in Z_KERNELS.items():
        write(kernel, [z_job(arm, s) for s in seeds for arm in SOURCES])
    write("t048-e1log", [log_job(s) for s in E1_NEW])


if __name__ == "__main__":
    main()
