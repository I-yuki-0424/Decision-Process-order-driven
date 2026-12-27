"""Re-check the mechanical items of the conformance table of the Phase-1 interim paper (standard library, git and network).

usage: python3 scripts/paper/check_conformance.py [-v]

Reads docs/Latex/phase1_interim/evidence/CONFORMANCE.md. For every row it checks the named result files against the items
  (1) schema v2 complete, clean tree, versions recorded, metrics reproduced from the stored rates
  (2) recorded commit reachable from a branch of the remote; `code_sha256` equals the code of that commit plus one runner
  (3) the plain copy is byte-identical to an LFS object of output/phase1, and that object is on the LFS remote
  (4) seeds: >= 1000 for tune/diag, < 1000 for final; exactly the seeds of the block (BLOCK_SEEDS), each once
  (5) one craftax version and one compute lane (device, or machine for predictors, and package versions) in the row
  (6) evaluator commit recorded; a changed training reward is labelled P5-contested
For the runs of TASK-20261226-048 (results/{Z,E1,RERUN} of T048) also:
  (2) commit on origin/main and built after the pre-registration (reruns: after amendment 1), whose text is unchanged; the job file at that
      commit holds the command, and the command gives the stored settings; settings equal the registered source or original file;
      the kernel recorded the same commit and one attempt with exit code 0; block Z has one commit, and compared arms have one code hash
  (3) the parameter file is on the LFS remote and has the sum listed in SHA256SUMS
  (4) seeds 192-201 / 574-583 occur in no other result file. One exception, added 2026-12-27 after this item had failed on them: the ordered
      reproduction reruns results/REPRO/<run>/REPRO__<arm>__s<seed>.json. Each is accepted only if the original results/Z/<arm>__s<seed>.json
      exists, every top-level field but the measured ones (RERUN_MAY_DIFFER) and the seeds in per_seed are equal, and neither a row of
      CONFORMANCE.md nor MANIFEST.csv covers it. A file there that breaks a condition is reported with the reason (rerun_problem)
and compares the outcome with the table. A `fail` row says in its note which items `fails (n)` (found here) and which are
`judged (n)` (found by reading, not checkable here). The first list must equal what this script finds; a `pass` row may have neither.
Every failing row must have an entry in RERUN_LIST.md. Result files are only read.
Exit 0: the table agrees; 1: a mismatch; 2: something could not be checked (network, git).
"""
import ast
import csv
import glob
import hashlib
import json
import math
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
T048 = "docs/experiments/2026-12-26_phase1_final"
sys.path[:0] = [os.path.join(ROOT, "scripts"), os.path.join(ROOT, T048)]
import make_jobs  # noqa: E402
from audit_phase1_results import audit_file  # noqa: E402
from check_lfs_remote import read_pointers, remote_present  # noqa: E402
from result_schema import load_result, validate  # noqa: E402

EVIDENCE = "docs/Latex/phase1_interim/evidence"
HEADER = ["id", "result files", "role", "evidence level", "verdict", "failing item or note"]
LEVELS = {"gate block", "tuning seeds", "oracle upper-bound control", "diagnostic"}
LANE_PACKAGES = ("jax", "jaxlib", "flax", "optax", "craftax")
# Seeds each arm of a block must have, from the pre-registration (README.md) of the experiment. First match wins.
BLOCK_SEEDS = [(re.compile(p), range(a, b + 1)) for p, a, b in (
    (r"truck_scale_study/results/final/(E1|G4)__", 62, 81),
    (r"phase1_push/results/finalA/", 82, 91), (r"phase1_push/results/finalB/", 92, 101),
    (r"phase1_push/results/finalC/", 102, 111), (r"phase1_push/results/finalD/", 112, 121),
    (r"phase1_push/results/finalE/", 122, 131), (r"phase1_push/results/finalF/", 132, 141),
    (r"phase1_push/results/finalG/", 142, 151), (r"phase1_push/results/finalH/", 152, 161),
    (r"phase1_push/results/finalI/", 162, 171),
    (r"g12_tuning/results/R1/(R0|R5)__", 4000, 4003), (r"g12_tuning/results/R[13]/", 4000, 4001),
    (r"sample_efficiency/results/R1/", 4000, 4003), (r"sample_efficiency/results/R5c/", 6000, 6003),
    (r"sample_efficiency/results/R[2-7]/", 5000, 5003),
    (r"sample_efficiency/results/finalJ/", 172, 181), (r"sample_efficiency/results/finalK/", 182, 191),
    (r"data_scaling_reuse/results/", 7000, 7003),
    (r"dyna_g12/results/S[1-4]/", 7100, 7103), (r"dyna_g12/results/F/", 7100, 7101), (r"dyna_g12/results/D/", 7190, 7190),
    (r"reuse_equal_steps/results/", 7300, 7303),
    (r"reward_memory/results/heads__", 7190, 7191), (r"reward_memory/results/", 7100, 7101),
    (r"oracle_limits/results/E[15]/", 7400, 7401), (r"oracle_limits/results/E[23]/", 7400, 7403),
    (r"offpolicy_recurrent/results/S1/", 7500, 7501),
    (r"phase1_final/results/Z/", 192, 201),
    (r"phase1_final/results/E1/X", 7400, 7403), (r"phase1_final/results/E1/", 7402, 7403),
    (r"phase1_final/results/RERUN/F_", 7100, 7101), (r"phase1_final/results/RERUN/", 7100, 7103))]
REGISTERED = {"Z": "0885e92", "E1": "0885e92", "RERUN": "52d584b"}   # commit of the README, for the reruns of its amendment 1
Z_SEEDS = {*range(192, 202), *range(574, 584)}
# Top-level fields in which a reproduction rerun may differ from its original: what was measured.
RERUN_MAY_DIFFER = {"per_seed", "reward_pct_mean", "reward_pct_se", "score_pct_mean", "score_pct_se"}
# Findings of audit_phase1_results.audit_file, by item. `code_absent` is left out: it knows one runner only, and (2) compares hashes.
AUDIT_ITEM = {"metric": 1, "granularity": 1, "aggregate": 1, "budget": 1, "eval": 1, "params": 1, "dirty": 1, "no_versions": 1,
              "seeds": 4, "no_eval_commit": 6}


def git(*args):
    return subprocess.run(["git", "-C", ROOT, *args], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True).stdout


def git_ok(*args):
    return subprocess.run(["git", "-C", ROOT, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def items(note, word):
    """Item numbers after `word` in a note: 'fails (1)(6); judged (5): text' -> {1, 6} for 'fails'."""
    return {int(n) for run in re.findall(word + r"((?:\s*\([1-6]\))+)", note) for n in re.findall(r"\d", run)}


def read_table(path):
    rows, inside = [], False
    with open(path, encoding="utf-8") as f:
        for line in f:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not line.startswith("|"):
                inside = False
            elif cells == HEADER:
                inside = True
            elif inside and not set(line.strip()) <= set("|-: "):
                if len(cells) != len(HEADER):
                    raise ValueError(f"{len(cells)} cells instead of {len(HEADER)}: {line.strip()[:80]}")
                rows.append(dict(zip(HEADER, cells)))
    return rows


class Remote:
    """What the git remote and the LFS remote hold."""

    def __init__(self):
        heads = dict(reversed(line.split()) for line in git("ls-remote", "--heads", "origin").decode().splitlines())
        tips, self.main = set(heads.values()), heads["refs/heads/main"]
        absent = [t for t in tips if not git_ok("cat-file", "-e", t)]
        if absent:   # objects only; no ref is changed
            git("fetch", "--quiet", "--no-tags", "origin", *absent)
        self.tips, self._on = sorted(tips), {}
        self.pointers, _ = read_pointers(ROOT, [os.path.join(ROOT, "output/phase1")])
        self.objects = dict(self.pointers.values())
        self.present = set()

    def has_commit(self, commit):
        if commit not in self._on:
            self._on[commit] = git_ok("cat-file", "-e", f"{commit}^{{commit}}") and any(
                git_ok("merge-base", "--is-ancestor", commit, t) for t in self.tips)
        return self._on[commit]

    def load_present(self, oids):
        endpoint = git("config", "-f", ".lfsconfig", "remote.origin.lfsurl").decode().strip()
        self.present = remote_present(ROOT, endpoint, {o: self.objects[o] for o in oids if o in self.objects})


_code = {}


def code_hashes(commit):
    """{code_sha256: runner} for src/ at `commit` plus one scripts/run_*.py, as epa_harness.code_sha256 computes it.
    Runs from a Windows checkout hashed CRLF line ends, so both forms are listed."""
    if commit not in _code:
        blobs = {}
        for path in git("ls-tree", "-r", "--name-only", commit, "src", "scripts").decode().splitlines():
            if path.endswith(".py") and (path.startswith("src/") or re.match(r"scripts/run_\w+\.py$", path)):
                blobs[path] = git("show", f"{commit}:{path}")
        _code[commit] = out = {}
        for crlf in (False, True):
            digest = {p: hashlib.sha256(b.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n") if crlf else b).digest()
                      for p, b in blobs.items()}
            for runner in (p for p in blobs if p.startswith("scripts/")):
                h = hashlib.sha256()
                for p in sorted([p for p in blobs if p.startswith("src/")] + [runner]):
                    h.update(p.encode())
                    h.update(digest[p])
                out[h.hexdigest()] = runner
    return _code[commit]


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def check_file(path, remote):
    """[(item, message)] of one result file, items 1-4 and 6."""
    found = []
    d = load_result(path)
    if d["kind"] != "run":
        return [(1, f"not a run result ({d['kind']})")]
    prov = d["provenance"] or {}
    packages = prov.get("packages") or {}
    missing = validate(d) + [k for k in ("git_dirty", "device") if prov.get(k) is None]
    missing += [f"packages.{k}" for k in LANE_PACKAGES if k not in packages]
    if missing:
        found.append((1, "missing " + ", ".join(missing)))
    if prov.get("git_dirty"):
        found.append((1, "git_dirty true"))
    rows = d["per_seed"] or []
    if d["seeds"] != [r.get("seed") for r in rows]:
        found.append((1, "`seeds` and `per_seed` differ"))
    if not all(math.isfinite(r.get(m, math.nan)) for r in rows for m in ("reward_pct", "score_pct")):
        found.append((1, "a metric is missing or not finite"))
    audit = []
    audit_file(path, d.raw, audit, _Discard())
    found += [(AUDIT_ITEM[a["code"]], a["msg"]) for a in audit if a["code"] in AUDIT_ITEM]

    commit = d["git_commit"] or ""
    if not remote.has_commit(commit):
        found.append((2, f"commit {commit[:8]} is on no branch of the remote"))
    elif prov.get("code_sha256") not in code_hashes(commit):
        found.append((2, f"code_sha256 is not that of commit {commit[:8]}"))
    if not d["config"] or d["arm_kwargs"] is None:
        found.append((2, "no config: the command cannot be rebuilt"))

    oid = sha256(path)
    if oid not in remote.objects:
        found.append((3, "no LFS object of output/phase1 has these bytes"))
    elif oid not in remote.present:
        found.append((3, f"LFS object {oid[:12]} is not on the remote"))

    if (d["config"] or {}).get("rew_small", 1.0) != 1.0 and "P5-contested" not in d["protocol"]:
        found.append((6, f"rew_small {d['config']['rew_small']} under the label {d['protocol']} (COMPLIANCE_AUDIT, P5)"))
    if t048_name(path):
        found += check_t048(path, d, remote)
    return found


_jobs, _foreign = {}, []


def t048_jobs():
    """{(block, run name): (kernel, job file, command, exit codes in the kernel log, commit in kernel_env)} of the T048 kernels."""
    if not _jobs:
        for env_path in glob.glob(f"{T048}/results/*/logs/kernel_env_*.json"):
            block = env_path.split("/")[-3]
            kernel = os.path.basename(env_path)[len("kernel_env_"):-len(".json")]
            if block not in REGISTERED:
                continue
            job_file = f"{T048}/jobs/{kernel.replace('trees-s', 'e1x-s')}.json"
            with open(env_path, encoding="utf-8") as f:
                commit = json.load(f)["code_commit"]
            with open(f"{T048}/results/{block}/logs/kernel_{kernel}.log", encoding="utf-8") as f:
                log = "".join(part["data"] for part in json.load(f))
            with open(job_file, encoding="utf-8") as f:
                for job in json.load(f):
                    codes = re.findall(rf"\b{re.escape(job['name'])}: rc=(-?\d+)", log)
                    _jobs[block, job["name"]] = (kernel, job_file, job["cmd"], codes, commit)
    return _jobs


def same_text(commit, path, until=None):
    """Is `path` (up to the line `until`) at `commit` the same as in this checkout?"""
    with open(path, encoding="utf-8") as f:
        now = f.read()
    then = git("show", f"{commit}:{path}").decode()
    return now.split(until)[0].rstrip() == then.split(until)[0].rstrip() if until else now == then


def command_differences(cmd, d, commit):
    """Settings of the stored file that the command does not give, read with the flags and defaults of the runner at `commit`."""
    make_jobs.tree_of = lambda path: ast.parse(git("show", f"{commit}:{path}"))
    args, row = make_jobs.parse(cmd), d["per_seed"][0]
    if cmd[1] != make_jobs.RUNNER:   # log, W0, W2, trees: the settings are constants of the runner, which code_sha256 fixes
        want = {"seed": row["seed"]}
        arm = args.get("arm") or args.get("arms")
        if arm:
            want["arm" if "arm" in args else "arms"] = d["predictor"]["arm"]
        if "rounds" in args:
            want.update(rounds=d["predictor"]["rounds"], threads=d["predictor"]["threads"])
        return [k for k, v in want.items() if args[k] != v]
    config = {k: v for k, v in d["config"].items() if k not in make_jobs.DYNA_KEYS}
    want = dict(arm=d["arm_key"], seeds=str(row["seed"]), dyna=d["config"].get("dyna", ""), eval_envs=row["eval_episodes"],
                eval_seed_offset=row["test_seed"] - row["seed"], **{k: d[k] for k in ("role", "protocol", "gate_id", "seed_convention", "tuning_budget")})
    bad = [k for k, v in want.items() if args[k] != v]
    bad += [k for k, v in (("arm_kwargs", d["arm_kwargs"]), ("dyna_kwargs", d["config"].get("dyna_kwargs", {}))) if json.loads(args[k]) != v]
    return bad + (["config"] if make_jobs.config_of(cmd) != config else [])


def source_differences(block, name, d):
    """Block Z against the source file of the README, reruns against the original file of the same arm and seed."""
    arm, seed = name.split("__s")
    if block == "Z":
        src = load_result(make_jobs.SOURCES[arm][0].replace("output/phase1/push_t025/", "docs/experiments/2026-10-08_phase1_push/results/"))
        if src["kind"] == "lfs_pointer":   # Z0 only: its source has no plain copy; make_jobs.py checks it when the file is pulled
            return []
        keys = ("arm_key", "arm_kwargs", "params_total", "params_deployed")
        return [k for k in keys if src[k] != d[k]] + (["config"] if {**make_jobs.OFF, **src["config"]} != d["config"] else [])
    if block == "RERUN":
        folder = next(arms[arm][0] for arms in make_jobs.RERUNS.values() if arm in arms)
        src = load_result(f"{folder}/{name}.json")
        keys = ("arm_key", "arm_kwargs", "config", "seeds", "role", "protocol", "gate_id", "seed_convention", "params_total", "params_deployed")
        return [k for k in keys if src[k] != d[k]] + (["test_seed"] if src["per_seed"][0]["test_seed"] != d["per_seed"][0]["test_seed"] else [])
    return []


def params_pointer(block, name):
    return f"output/phase1/final_t048/{'E1/' if block == 'E1' else ''}params/{name}__params.pkl"


def t048_name(path):
    """(block, run name) of a result file of TASK-048, else None."""
    m = re.fullmatch(re.escape(T048) + r"/results/(Z|E1|RERUN)/(\w+)\.json", path)
    return m and m.groups()


def check_t048(path, d, remote):
    """[(item, message)]: the items that only the runs of TASK-048 can be held to."""
    block, name = t048_name(path)
    commit, registered, found = d["git_commit"], REGISTERED[block], []
    if (block, name) not in t048_jobs():
        return [(2, "in no job file")]
    kernel, job_file, cmd, codes, kernel_commit = t048_jobs()[block, name]
    if not git_ok("merge-base", "--is-ancestor", commit, remote.main):
        found.append((2, "commit is not on origin/main"))
    if not git_ok("merge-base", "--is-ancestor", registered, commit):
        found.append((2, f"commit does not contain the registration {registered}"))
    if not same_text("0885e92", f"{T048}/README.md", "## Amendments") or not same_text("52d584b", f"{T048}/README.md", "### Amendment 2"):
        found.append((2, "the README changed after its registration"))
    if kernel_commit != commit or not same_text(commit, job_file):
        found.append((2, f"kernel {kernel} or its job file belongs to another commit"))
    if codes != ["0"]:
        found.append((2, f"exit codes {codes} in the log of kernel {kernel}"))
    found += [(2, f"the command does not give the stored {k}") for k in command_differences(cmd, d, commit)]
    found += [(2, f"{k} differs from the source file") for k in source_differences(block, name, d)]
    listed = set()
    for sums in glob.glob(f"{T048}/results/{block}/**/SHA256SUMS", recursive=True):
        with open(sums, encoding="utf-8") as f:
            listed |= {line.split()[0] for line in f if line.split()[1].lstrip("*") == f"{name}__params.pkl"}
    oid = remote.pointers.get(params_pointer(block, name), (None,))[0]
    if listed != {oid} or oid not in remote.present:
        found.append((3, "parameter file: SHA256SUMS, LFS object and remote do not agree"))
    return found


def quoted_files():
    """Paths that a row of CONFORMANCE.md or of MANIFEST.csv covers."""
    patterns = [p for row in read_table(f"{EVIDENCE}/CONFORMANCE.md") for p in re.findall(r"`([^`]+)`", row["result files"])]
    with open(f"{EVIDENCE}/MANIFEST.csv", encoding="utf-8", newline="") as f:
        listed = {row["result_path"] for row in csv.DictReader(f)}
    return listed.union(*(glob.glob(p, recursive=True) for p in patterns))


def rerun_problem(path, quoted):
    """Why the file is not a genuine reproduction rerun of a block Z run; None if it is one."""
    m = re.fullmatch(re.escape(T048) + r"/results/REPRO/[^/]+/REPRO__(\w+?__s\d+)\.json", path)
    if not m:
        return "not a reproduction rerun"
    original = f"{T048}/results/Z/{m[1]}.json"
    if not os.path.isfile(original):
        return f"no original {original}"
    try:
        new, old = load_result(path).raw, load_result(original).raw
    except ValueError:
        return "unreadable"
    if not isinstance(new, dict) or not isinstance(old, dict):
        return "unreadable"
    absent = object()
    differ = sorted(k for k in (new.keys() | old.keys()) - RERUN_MAY_DIFFER if new.get(k, absent) != old.get(k, absent))
    if differ:
        return "differs from the original in " + ", ".join(differ)
    try:
        seeds = [[(row["seed"], row["test_seed"]) for row in d["per_seed"]] for d in (new, old)]
    except (KeyError, TypeError):
        return "no seeds in per_seed"
    if seeds[0] != seeds[1]:
        return "seeds in per_seed differ from the original"
    return "covered by CONFORMANCE.md or MANIFEST.csv" if path in quoted else None


def foreign_z_seeds():
    """'path (reason)' of the result files outside block Z that carry one of its seeds, by name or by content, and are no genuine rerun."""
    if not _foreign:
        _foreign.append([])
        quoted = quoted_files()
        for root in ("docs/experiments", "output"):
            for path in glob.glob(f"{root}/**/*.json", recursive=True):
                if path.startswith((f"{T048}/results/Z/", "output/phase1/final_t048/Z/")):
                    continue
                named = re.search(r"s(\d+)\.json$", path)
                seeds = {int(named[1])} if named else set()
                try:
                    d = load_result(path)
                except ValueError:
                    d = {}
                for row in d.get("per_seed") or []:
                    if isinstance(row, dict):
                        seeds |= {s for s in (row.get("seed"), row.get("test_seed")) if isinstance(s, int)}
                problem = rerun_problem(path, quoted) if seeds & Z_SEEDS else None
                if problem:
                    _foreign[0].append(f"{path} ({problem})")
    return _foreign[0]


class _Discard(dict):
    """audit_file collects outcomes for its duplicate check, which is not used here."""

    def __missing__(self, key):
        return []


def lane_of(d, prov):
    """The device; for a predictor scored on a stored log the machine it ran on ('kaggle', 'pc'): trees need no GPU, networks do."""
    lane = (d.get("predictor") or {}).get("lane")
    return re.split("[:-]", lane)[0] if lane else prov.get("device")


def check_row(paths, per_file):
    """{item: [messages]} of one row."""
    found, arms, lanes, code = {}, {}, set(), {}
    for path in paths:
        for item, message in per_file[path]:
            found.setdefault(item, []).append(f"{os.path.basename(path)}: {message}")
        d = load_result(path)
        prov = d["provenance"] or {}
        lanes.add((lane_of(d, prov),) + tuple((prov.get("packages") or {}).get(k) for k in LANE_PACKAGES))
        arms.setdefault(re.sub(r"s\d+\.json$", "", path), []).extend(d["seeds"] or [])
        if t048_name(path):
            code.setdefault(t048_name(path)[0], set()).add((d["git_commit"], prov.get("code_sha256")))
    for arm, seeds in arms.items():
        expected = next((r for p, r in BLOCK_SEEDS if p.search(arm)), None)
        if expected is None or sorted(seeds) != list(expected):
            found.setdefault(4, []).append(f"{arm}*: seeds {sorted(seeds)}, block has {expected and list(expected)}")
    if len(code.get("Z", ())) > 1 or len({sha for _, sha in code.get("RERUN", ())}) > 1:
        found.setdefault(2, []).append("compared runs come from different code")
    if "Z" in code and foreign_z_seeds():
        found.setdefault(4, []).append(f"block Z seeds also in {foreign_z_seeds()[:3]}")
    if len(lanes) > 1:
        found.setdefault(5, []).append("mixed lanes: " + "; ".join(sorted(" ".join(map(str, lane)) for lane in lanes)))
    return found


def main(verbose):
    os.chdir(ROOT)
    rows = read_table(os.path.join(EVIDENCE, "CONFORMANCE.md"))
    with open(os.path.join(EVIDENCE, "RERUN_LIST.md"), encoding="utf-8") as f:
        listed = {c.strip() for line in f if line.startswith("|") for c in line.split("|")[1].split(",")}
    problems = [] if rows else ["no table row found"]
    files = {}
    for row in rows:
        paths = []
        for pattern in re.findall(r"`([^`]+)`", row["result files"]):
            hits = sorted(glob.glob(pattern))
            if not hits:
                problems.append(f"{row['id']}: no file matches {pattern}")
            paths += hits
        files[row["id"]] = paths
        if len(set(paths)) != len(paths):
            problems.append(f"{row['id']}: a file is matched twice")
    if len(files) != len(rows):
        problems.append("a row id is used twice")

    unique = sorted({p for paths in files.values() for p in paths})
    try:
        remote = Remote()
        params = {params_pointer(*t048_name(p)) for p in unique if t048_name(p)}
        remote.load_present({sha256(p) for p in unique} | {remote.pointers[p][0] for p in params if p in remote.pointers})
        per_file = {p: check_file(p, remote) for p in unique}
    except (subprocess.CalledProcessError, OSError, KeyError, RuntimeError, json.JSONDecodeError) as error:
        print(f"could not check: {type(error).__name__}: {error}", file=sys.stderr)
        return 2

    counts = {"pass": 0, "fail": 0}
    for row in rows:
        name, verdict, note = row["id"], row["verdict"], row["failing item or note"]
        found = check_row(files[name], per_file)
        stated, judged = items(note, "fails"), items(note, "judged")
        if verdict not in counts:
            problems.append(f"{name}: verdict {verdict!r}")
            continue
        counts[verdict] += 1
        if row["evidence level"] not in LEVELS:
            problems.append(f"{name}: evidence level {row['evidence level']!r}")
        if stated != set(found):
            problems.append(f"{name}: table says fails {sorted(stated)}, files say {sorted(found)}: "
                            + "; ".join(m[0] for _, m in sorted(found.items())))
        if (verdict == "fail") != bool(stated or judged):
            problems.append(f"{name}: verdict {verdict} does not fit the items in its note")
        if (verdict == "fail") != (name in listed):
            problems.append(f"{name}: verdict {verdict}, " + ("but" if name in listed else "not") + " in RERUN_LIST.md")
        if verbose:
            print(f"{verdict} {name}: {len(files[name])} files, mechanical {sorted(found) or 'none'}, judged {sorted(judged) or 'none'}")
            for item, messages in sorted(found.items()):
                print(f"    ({item}) {len(messages)}x, first: {messages[0]}")
    unknown = listed - set(files) - {"result", "id"}
    problems += [f"RERUN_LIST.md names {n!r}, which is no row" for n in sorted(unknown) if n and not set(n) <= set("-: ")]
    print(f"{len(rows)} rows ({counts['pass']} pass, {counts['fail']} fail), {len(unique)} result files, {len(problems)} mismatches")
    for p in problems:
        print("MISMATCH " + p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main("-v" in sys.argv[1:]))
