"""Re-check the mechanical items of the conformance table of the Phase-1 interim paper (standard library, git and network).

usage: python3 scripts/paper/check_conformance.py [-v]

Reads docs/Latex/phase1_interim/evidence/CONFORMANCE.md. For every row it checks the named result files against the items
  (1) schema v2 complete, clean tree, versions recorded, metrics reproduced from the stored rates
  (2) recorded commit reachable from a branch of the remote; `code_sha256` equals the code of that commit plus one runner
  (3) the plain copy is byte-identical to an LFS object of output/phase1, and that object is on the LFS remote
  (4) seeds: >= 1000 for tune/diag, < 1000 for final; exactly the seeds of the block (BLOCK_SEEDS), each once
  (5) one craftax version and one compute lane (device, or machine for predictors, and package versions) in the row
  (6) evaluator commit recorded; a changed training reward is labelled P5-contested
and compares the outcome with the table. A `fail` row says in its note which items `fails (n)` (found here) and which are
`judged (n)` (found by reading, not checkable here). The first list must equal what this script finds; a `pass` row may have neither.
Every failing row must have an entry in RERUN_LIST.md. Result files are only read.
Exit 0: the table agrees; 1: a mismatch; 2: something could not be checked (network, git).
"""
import glob
import hashlib
import json
import math
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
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
    (r"offpolicy_recurrent/results/S1/", 7500, 7501))]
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
        tips = {line.split()[0] for line in git("ls-remote", "--heads", "origin").decode().splitlines()}
        absent = [t for t in tips if not git_ok("cat-file", "-e", t)]
        if absent:   # objects only; no ref is changed
            git("fetch", "--quiet", "--no-tags", "origin", *absent)
        self.tips, self._on = sorted(tips), {}
        pointers, _ = read_pointers(ROOT, [os.path.join(ROOT, "output/phase1")])
        self.objects = dict(pointers.values())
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
    return found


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
    found, arms, lanes = {}, {}, set()
    for path in paths:
        for item, message in per_file[path]:
            found.setdefault(item, []).append(f"{os.path.basename(path)}: {message}")
        d = load_result(path)
        prov = d["provenance"] or {}
        lanes.add((lane_of(d, prov),) + tuple((prov.get("packages") or {}).get(k) for k in LANE_PACKAGES))
        arms.setdefault(re.sub(r"s\d+\.json$", "", path), []).extend(d["seeds"] or [])
    for arm, seeds in arms.items():
        expected = next((r for p, r in BLOCK_SEEDS if p.search(arm)), None)
        if expected is None or sorted(seeds) != list(expected):
            found.setdefault(4, []).append(f"{arm}*: seeds {sorted(seeds)}, block has {expected and list(expected)}")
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
        remote.load_present({sha256(p) for p in unique})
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
