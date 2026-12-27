#!/usr/bin/env python3
"""TASK-048: docs/Latex/phase1_interim/evidence/MANIFEST.csv, one row per run behind a `pass` row of CONFORMANCE.md
(standard library and git; no network, no LFS download).

Every value comes from a file. `command_source` says where `command` comes from:
  job file: <path>   the committed job file of the kernel that ran it, checked against the settings stored in the result;
  rebuilt: ...       no committed job file: built from the stored config with the flags of the driver script at the recorded
                     commit (the script whose hash the result stores), and checked the same way. `--out` is a new name.
Result hashes are of the files; a parameter hash is SHA256SUMS of the run, checked against the LFS pointer or the file.
Runs before TASK-048 saved no parameters in the repository: `not saved`.

  python3 scripts/paper/build_manifest.py           # write the manifest
  python3 scripts/paper/build_manifest.py --check   # recompute every hash and row, compare, check the coverage
"""
import ast
import csv
import glob
import hashlib
import io
import json
import os
import re
import shlex
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts/paper"))
import check_conformance as cc  # noqa: E402

OUT = f"{cc.EVIDENCE}/MANIFEST.csv"
COLUMNS = ("run_id", "arm", "seed", "role", "protocol", "lane", "commit", "command", "command_source", "result_path",
           "result_sha256", "params_path", "params_sha256")
NOT_SAVED = "not saved"
REPLAY_KEYS = ("replay_k", "rho_bar", "replay_equal_steps")   # what run_epa_mini.py adds to the config of a --replay-k run
TASKS = {"2026-10-05_truck_scale_study": "t024", "2026-10-08_phase1_push": "t025", "2026-10-19_phase1_g12_tuning": "t026",
         "2026-10-22_sample_efficiency": "t027", "2026-10-25_data_scaling_reuse": "t028",
         "2026-12-22_reuse_equal_steps": "t043", "2026-12-22_reward_memory": "t044",
         "2026-12-23_predictor_ab_oracle_limits": "t046", "2026-12-26_offpolicy_recurrent": "t047",
         "2026-12-26_phase1_final": "t048"}
# Lane of a CPU run, by experiment (the README of each names the machine). GPU runs: by the stored device.
CPU_LANES = {"t026": "cloud-cpu", "t043": "pc-cpu"}
GPU_LANES = {"Tesla T4": "kaggle-t4", "NVIDIA GeForce RTX 3060 Ti": "pc-rtx3060ti"}


def read(path):
    with open(path, "rb") as f:
        return f.read()


def file_sha256(path):
    """sha256 of the content; an LFS pointer names it as its oid."""
    raw = read(path)
    if raw.startswith(b"version https://git-lfs"):
        return raw.split(b"oid sha256:")[1].split()[0].decode()
    return hashlib.sha256(raw).hexdigest()


def pass_files():
    """The result files of all `pass` rows of the conformance table."""
    files = set()
    for row in cc.read_table(f"{cc.EVIDENCE}/CONFORMANCE.md"):
        if row["verdict"] != "pass":
            continue
        for pattern in re.findall(r"`([^`]+)`", row["result files"]):
            hits = glob.glob(pattern)
            if not hits:
                sys.exit(f"{row['id']}: no file matches {pattern}")
            files |= set(hits)
    if not files:
        sys.exit("no pass row found")
    return sorted(files)


def runner_of(d):
    runner = cc.code_hashes(d["git_commit"]).get(d["provenance"].get("code_sha256"))
    if not runner:
        sys.exit(f"no script at {d['git_commit']} has the stored code_sha256")
    return runner


def rq_differences(cmd, d):
    """The same for run_epa_rq.py: the result stores what the configuration id of the command sets, not the id itself."""
    commit, row, config = d["git_commit"], d["per_seed"][0], d["config"]
    tree = ast.parse(cc.git("show", f"{commit}:{cmd[1]}"))
    table = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "CONFIGS")
    flags = dict(zip(cmd[2::2], cmd[3::2]))
    want = {"--seeds": str(row["seed"]), "--steps": str(config["total_steps"]), "--role": d["role"], "--protocol": d["protocol"],
            "--eval-envs": str(row["eval_episodes"]), "--tuning-budget": d["tuning_budget"]}
    bad = [k for k, v in want.items() if flags.get(k) != v]
    if int(flags.get("--eval-seed-offset", 0)) != row["test_seed"] - row["seed"]:
        bad.append("--eval-seed-offset")
    if table.get(flags.get("--config")) != (config["utd"], bool(config["reset_at"]), bool(config["tp_coef"])):
        bad.append("--config")
    return bad


def differences(cmd, d):
    """Settings of the stored result that the command does not give."""
    commit, row = d["git_commit"], d["per_seed"][0]
    if cmd[0] != "python" or cmd[1] != runner_of(d):
        return ["script"]
    if cmd[1] == "scripts/run_epa_rq.py":
        return rq_differences(cmd, d)
    if cmd[1] != cc.make_jobs.RUNNER:
        return cc.command_differences(cmd, d, commit)
    cc.make_jobs.tree_of = lambda path: ast.parse(cc.git("show", f"{commit}:{path}"))
    args = cc.make_jobs.parse(cmd)
    config = {k: v for k, v in d["config"].items() if k not in cc.make_jobs.DYNA_KEYS + REPLAY_KEYS}
    want = dict(arm=d["arm_key"], seeds=str(row["seed"]), role=d["role"], protocol=d["protocol"], gate_id=d["gate_id"],
                seed_convention=d["seed_convention"], tuning_budget=d["tuning_budget"], eval_envs=row["eval_episodes"],
                eval_seed_offset=row["test_seed"] - row["seed"], dyna=d["config"].get("dyna", ""))
    want.update({k: d["config"][k] for k in REPLAY_KEYS if k in d["config"]})
    # an option that the script did not have at that commit must be unused in the stored result
    bad = [k for k, v in want.items() if (args[k] != v if k in args else k in ("arm", "seeds", "role", "protocol") or bool(v)
                                          and k in ("gate_id", "dyna", *REPLAY_KEYS))]
    if args.get("replay_k") and "replay_k" not in d["config"]:
        bad.append("replay_k")
    bad += [k for k, v in (("arm_kwargs", d["arm_kwargs"]), ("dyna_kwargs", d["config"].get("dyna_kwargs", {})))
            if (json.loads(args[k]) if k in args else {}) != v]
    return bad + (["config"] if cc.make_jobs.config_of(cmd) != config else [])


def stored_job(path, d):
    """(command, job file) of the committed job file of an older experiment that ran this result, else None."""
    experiment = "/".join(path.split("/")[:3])
    block, name = path.split("/")[-2], os.path.basename(path)[:-len(".json")]
    job_files = [f for p in ("jobs/*.json", "*_jobs/*.json", "results/*/jobs*.json") for f in glob.glob(f"{experiment}/{p}")]
    for job_file in sorted(job_files, key=lambda f: (block.lower() not in f[len(experiment):].lower(), f)):
        for job in json.loads(read(job_file)):
            if job["name"] != name or differences(job["cmd"], d):
                continue
            command = shlex.join(job["cmd"])
            for key, value in job.get("env", {}).items():
                log = f"{experiment}/results/{block}/translog__s{d['per_seed'][0]['seed']}.json"
                if key == "DPOD_POLICY_RECORD" and os.path.exists(log) and json.loads(value) == json.loads(read(log)):
                    command = f'{key}="$(cat {log})" {command}'
                else:
                    command = f"{key}={shlex.quote(value)} {command}"
            return command, f"job file: {job_file}"
    return None


def rebuilt(path, d):
    """The command built from the stored config with the flags of the driver script at the recorded commit."""
    commit, runner, row = d["git_commit"], runner_of(d), d["per_seed"][0]
    cc.make_jobs.tree_of = lambda p: ast.parse(cc.git("show", f"{commit}:{p}"))
    flags = cc.make_jobs.runner_flags(runner)
    by_dest = {dest: (flag, default, store) for flag, (dest, _, default, store) in flags.items()}
    mid = row.get("intermediate_evals")   # --eval-at: the env steps at which the stored evaluations were made
    values = {k: v for k, v in d["config"].items() if k not in cc.make_jobs.DYNA_KEYS and k != "anneal_lr"}
    values["steps"] = values.pop("total_steps")
    values.update(arm=d["arm_key"], arm_kwargs=json.dumps(d["arm_kwargs"]), seeds=str(row["seed"]), role=d["role"],
                  protocol=d["protocol"], eval_envs=row["eval_episodes"], eval_seed_offset=row["test_seed"] - row["seed"],
                  seed_convention=d["seed_convention"], tuning_budget=d["tuning_budget"], gate_id=d["gate_id"],
                  dyna=d["config"].get("dyna"),
                  dyna_kwargs=json.dumps(d["config"]["dyna_kwargs"]) if "dyna_kwargs" in d["config"] else None)
    if mid:
        values["eval_at"] = ",".join(str(m["env_steps"]) for m in mid)
    cmd = ["python", runner]
    for dest, value in values.items():
        if dest not in by_dest:
            continue                                  # an option the script did not have then; checked below
        flag, default, store = by_dest[dest]
        if value is None or (store and not value):
            continue
        cmd += [flag] if store else [flag, str(value)]
    cmd += ["--out", os.path.basename(path)]
    bad = differences(cmd, d)
    if bad:
        sys.exit(f"{path}: the rebuilt command does not give the stored {bad}")
    return shlex.join(cmd), f"rebuilt: stored config, flags of {runner} at {commit[:8]}"


def lane_of(task, d):
    prov = d["provenance"]
    predictor = (d.get("predictor") or {}).get("lane")
    if predictor:
        kind = predictor.split(":")[0]
        return "kaggle-t4" if kind == "kaggle" else kind
    if prov["device"] == "cpu":
        return CPU_LANES[task]
    return GPU_LANES[prov["device"]]


def params_of(path, name):
    """(path, sha256) of the saved parameters; only the runs of TASK-048 have them."""
    t048 = cc.t048_name(path)
    if not t048:
        return NOT_SAVED, NOT_SAVED
    params = cc.params_pointer(t048[0], name)
    listed = {line.split()[0] for sums in glob.glob(f"{cc.T048}/results/{t048[0]}/**/SHA256SUMS", recursive=True)
              for line in read(sums).decode().splitlines() if line.split()[1].lstrip("*") == f"{name}__params.pkl"}
    if not listed and not os.path.exists(params):
        return NOT_SAVED, NOT_SAVED
    if not os.path.exists(params) or listed != {file_sha256(params)}:
        sys.exit(f"{params}: the file and SHA256SUMS {sorted(listed)} do not agree")
    return params, file_sha256(params)


def row_of(path):
    d = cc.load_result(path)
    name = os.path.basename(path)[:-len(".json")]
    arm, seed = name.split("__s")
    if d["seeds"] != [int(seed)] or len(d["per_seed"]) != 1:
        sys.exit(f"{path}: not one run of seed {seed}: {d['seeds']}")
    task, block = TASKS[path.split("/")[2]], path.split("/")[-2]
    run_id = f"{task}-{name}" if block in ("results", "Z") else f"{task}-{block}-{name}"
    if cc.t048_name(path):
        _, job_file, cmd, _, _ = cc.t048_jobs()[cc.t048_name(path)]
        command, source = shlex.join(cmd), f"job file: {job_file}"
        for job in json.loads(read(job_file)):
            if job["name"] == name and job.get("env"):   # the record of the policy that collected the log
                log = f"{cc.T048}/results/E1/translog__s{seed}.json"
                value = job["env"]["DPOD_POLICY_RECORD"]
                if list(job["env"]) != ["DPOD_POLICY_RECORD"]:
                    sys.exit(f"{job_file}: unknown environment variables {list(job['env'])}")
                if not os.path.exists(log):
                    log = f"docs/experiments/2026-12-23_predictor_ab_oracle_limits/results/E1/translog__s{seed}.json"
                prefix = (f'"$(cat {log})"' if json.loads(value) == json.loads(read(log)) else shlex.quote(value))
                command = f"DPOD_POLICY_RECORD={prefix} {command}"
    else:
        command, source = stored_job(path, d) or rebuilt(path, d)
    params_path, params_sha256 = params_of(path, name)
    return dict(run_id=run_id, arm=arm, seed=int(seed), role=d["role"], protocol=d["protocol"], lane=lane_of(task, d),
                commit=d["git_commit"], command=command, command_source=source, result_path=path,
                result_sha256=file_sha256(path), params_path=params_path, params_sha256=params_sha256)


def build():
    rows = sorted((row_of(p) for p in pass_files()), key=lambda r: (r["run_id"].split("-")[0], r["result_path"].rsplit("/", 1)[0],
                                                                   r["arm"], r["seed"]))
    ids = [r["run_id"] for r in rows]
    if len(set(ids)) != len(ids):
        sys.exit("a run_id is used twice")
    empty = [(r["run_id"], k) for r in rows for k in COLUMNS if r[k] in ("", None)]
    if empty:
        sys.exit(f"empty fields: {empty[:5]}")
    return rows


def check(rows):
    """[problem]: the stored manifest against the recomputed rows (hashes included) and the pass rows."""
    with open(OUT, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        columns, stored = tuple(reader.fieldnames or ()), list(reader)
    if columns != COLUMNS:
        return [f"columns are {columns}"]
    have = {r["result_path"]: r for r in stored}
    want = {r["result_path"]: {k: str(v) for k, v in r.items()} for r in rows}
    problems = [f"{p}: covered by a pass row, not in the manifest" for p in sorted(set(want) - set(have))]
    problems += [f"{p}: in the manifest, behind no pass row" for p in sorted(set(have) - set(want))]
    if len(have) != len(stored):
        problems.append("a result file has two rows")
    for path in sorted(set(want) & set(have)):
        problems += [f"{path}: {k} differs from the recomputed value" for k in COLUMNS if have[path][k] != want[path][k]]
    return problems


def main(args):
    if args not in ([], ["--check"]):
        sys.exit(__doc__)
    os.chdir(ROOT)
    rows = build()
    saved = sum(r["params_sha256"] != NOT_SAVED for r in rows)
    if args:
        problems = check(rows)
        for p in problems[:30]:
            print("MISMATCH " + p)
        print(f"{len(rows)} runs behind the pass rows, {len(rows)} result and {saved} parameter hashes recomputed, "
              f"{len(problems)} mismatches")
        return 1 if problems else 0
    out = io.StringIO()
    w = csv.DictWriter(out, COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        f.write(out.getvalue())
    print(f"{len(rows)} rows ({saved} with saved parameters) -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
