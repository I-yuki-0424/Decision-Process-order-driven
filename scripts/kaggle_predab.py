"""TASK-046 (k1): run an explicit list of jobs (scripts/run_epa_mini.py command lines) on a private Kaggle 2 x T4 kernel
(or, with --lane cpu, a CPU-only kernel) with the PC lane's package versions. Standard library only (the VPS python has no numpy).

  python3 scripts/kaggle_predab.py build --kernel t046-a --jobs FILE.json     # writes kaggle_kernel_t046/t046-a/
  #   build ... --kernel-source USER/SLUG (repeatable): mount that kernel's output under /kaggle/input
  #   build ... --lane cpu: no GPU, JAX_PLATFORMS=cpu, xgboost-cpu installed, one job at a time (default --lane gpu)
  python3 scripts/kaggle_predab.py push --kernel t046-a
  python3 scripts/kaggle_predab.py wait --kernel t046-a [--limit-min 720]     # one status check per minute; exit 0 complete, 1 error, 2 time limit
  python3 scripts/kaggle_predab.py status --kernel t046-a
  python3 scripts/kaggle_predab.py fetch --kernel t046-a DIR                  # results, logs, params -> DIR; lists missing ones (exit 1)

FILE.json: a list of {"name", "cmd", "out", "sec", "env"}. cmd = ["python", "scripts/x.py", ..., "--out", "-"]; the --out value
is replaced by `out` (relative path). A script that names its own files uses "--out-dir", "<relative dir>" in cmd and, instead of `out`,
"outs": the list of files it must leave there, written like `out`, i.e. including the directory (["trees/X0__s7400.json", ...]). sec = expected seconds (a job is skipped when 1.5 x sec would pass the 11 h limit).
env = extra variables (optional). One job per GPU at a time. The kernel embeds src/**/*.py and the scripts named by the jobs
(plus sibling scripts they import) from the committed tree; uncommitted changes in src/ or scripts/ are refused, and so
is a HEAD that no branch on origin contains.
`--save-params <relative dir>` in cmd: fetch copies the saved parameters to DIR/params/ and writes DIR/params/SHA256SUMS over every file
there. Every kernel records its Kaggle image, packages, GPU driver and CPU: fetch stores that as DIR/logs/kernel_env_<kernel>.json.

The Kaggle CLI runs in Docker (volume dpod-kaggle-venv). The credential is kaggle.json of the MAIN checkout (worktrees have
none), mounted read-only; it never enters a kernel. CLI 1.7.4.5 does not send `machine_shape`: the GPU is Kaggle's default,
and a gpu kernel aborts unless it got two T4.
"""
import argparse
import ast
import base64
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KROOT = "kaggle_kernel_t046"
USER = "bfloat16"
RESULTS = "/tmp/results"   # inside the kernel; packed into one bundle so the CLI's first output page holds everything
PINS = {"jax": "0.12.1", "jaxlib": "0.12.1", "jax-cuda12-plugin": "0.12.1", "flax": "0.12.12", "optax": "0.2.9",
        "craftax": "1.7.0", "numpy": "2.5.5"}   # PC lane (scripts/pc/dpod_pc.sh); numpy 2.5.5 needs Python >= 3.12
INSTALL = ["jax[cuda12]==" + PINS["jax"]] + [f"{p}=={PINS[p]}" for p in ("flax", "optax", "craftax", "numpy")]
CPU_PINS = {**{p: v for p, v in PINS.items() if p != "jax-cuda12-plugin"}, "xgboost-cpu": "3.5.0"}   # --lane cpu
CPU_INSTALL = [f"{p}=={v}" for p, v in CPU_PINS.items()]
RESERVED_ENV = {"GIT_COMMIT", "GIT_DIRTY", "EVALUATOR_COMMIT", "KAGGLE_RUN", "CUDA_VISIBLE_DEVICES",
                "XLA_PYTHON_CLIENT_PREALLOCATE", "PYTHONUNBUFFERED"}

SETUP_CELL = r'''
import os, subprocess, sys
print("kaggle python", sys.version.split()[0], flush=True)
ENV = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "MPLBACKEND")}
ENV.update(PYTHONUNBUFFERED="1", XLA_PYTHON_CLIENT_PREALLOCATE="false")
if LANE == "cpu":
    ENV["JAX_PLATFORMS"] = "cpu"
VPY = "/tmp/venv/bin/python"
def sh(*c, cwd=None):   # RuntimeError, not SystemExit: a failed cell must end the kernel with status "error"
    p = subprocess.Popen(c, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=ENV, cwd=cwd)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait():
        raise RuntimeError(f"rc={p.returncode}: {c[:4]}")
sh(sys.executable, "-m", "pip", "install", "-q", "uv")
sh(sys.executable, "-m", "uv", "venv", "--python", "3.12", "/tmp/venv")
sh(sys.executable, "-m", "uv", "pip", "install", "--python", VPY, *INSTALL)
FREEZE = [sys.executable, "-m", "uv", "pip", "freeze", "--python", VPY]
'''

# Kaggle's docker-python image sets BUILD_DATE and GIT_COMMIT and writes /etc/git_commit and /etc/build_date. Values are taken from a fixed
# list only, because the environment also holds access tokens; of the other KAGGLE* variables only the names are kept.
ENV_CELL = r'''
import json, os, platform, re, subprocess
def text(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None
def output(*c):
    try:
        return subprocess.run(c, capture_output=True, text=True, check=True, env=ENV).stdout
    except (OSError, subprocess.CalledProcessError):
        return ""
image_env = {k: os.environ[k] for k in ("KAGGLE_DOCKER_IMAGE", "BUILD_DATE", "GIT_COMMIT", "KAGGLE_KERNEL_RUN_TYPE") if os.environ.get(k)}
image_files = {p: text(p) for p in ("/etc/git_commit", "/etc/build_date") if text(p)}
sources = [("KAGGLE_DOCKER_IMAGE", image_env), ("/etc/git_commit", image_files), ("GIT_COMMIT", image_env)]
source = next((k for k, d in sources if k in d), None)
smi = output("nvidia-smi")
gpus = [l.split(", ") for l in output("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader").splitlines() if l]
cuda = re.search(r"CUDA Version:\s*([0-9.]+)", smi)
info = dict(kernel=KERNEL, lane=LANE, code_commit=COMMIT, image_id=next((d[source] for k, d in sources if k == source), None),
            image_id_source=source, image_env=image_env, image_files=image_files,
            kaggle_variable_names=sorted(k for k in os.environ if k.startswith("KAGGLE")), os_release=text("/etc/os-release"),
            kaggle_python=platform.python_version(), python=output(VPY, "-c", "import platform; print(platform.python_version())").strip(),
            pip_freeze=output(*FREEZE).splitlines(), gpu_names=[g[0] for g in gpus], nvidia_driver=gpus[0][1] if gpus else None,
            cuda_version=cuda.group(1) if cuda else None,
            cpu_model=next((l.split(":", 1)[1].strip() for l in (text("/proc/cpuinfo") or "").splitlines() if l.startswith("model name")), None),
            cpu_count=os.cpu_count())
os.makedirs(RESULTS, exist_ok=True)
with open(RESULTS + "/kernel_env.json", "w") as f:
    json.dump(info, f, indent=1)
print("kernel_env", {k: v for k, v in info.items() if k not in ("pip_freeze", "os_release")}, flush=True)
if not info["pip_freeze"]:
    raise RuntimeError("no package list of the job venv")
'''

CHECK = r'''
import json, platform, sys
from importlib import metadata
import jax
want = json.loads(sys.argv[1])
got = {p: metadata.version(p) for p in want}
devs = [d.device_kind for d in jax.devices()]
print("venv python", platform.python_version(), "versions", got, "backend", jax.default_backend(), "devices", devs)
bad = {p: (want[p], got[p]) for p in want if want[p] != got[p]}
if bad:
    sys.exit(f"abort: imported versions differ (wanted, got): {bad}")
if sys.argv[2] == "cpu":
    if jax.default_backend() != "cpu":
        sys.exit(f"abort: need the cpu backend, got {jax.default_backend()} {devs}")
elif jax.default_backend() != "gpu" or len(devs) != 2 or any("T4" not in d for d in devs):
    sys.exit(f"abort: need 2 x T4, got {jax.default_backend()} {devs}")
'''

RUN_CELL = r'''
import tarfile
try:
    sh(VPY, "runner.py", cwd="/tmp/code")
finally:
    with tarfile.open("/kaggle/working/bundle.tar.gz", "w:gz") as tf:
        if os.path.isdir(RESULTS):
            tf.add(RESULTS, arcname=".")
'''


def die(msg):
    raise SystemExit("kaggle_predab: " + msg)


def git(*args):
    return subprocess.check_output(["git", *args])


def from_source(path, name):
    """A top-level function or string constant of a sibling script, without importing that module (its imports need numpy
    or a sweep module)."""
    for node in ast.parse(open(path, encoding="utf-8").read()).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            ns = {"subprocess": subprocess}
            exec(compile(ast.Module([node], []), path, "exec"), ns)
            return ns[name]
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    die(f"{name} not found in {path}")


def parents(path):
    """Every directory above a relative path: a/b/c.json -> a/b, a."""
    while path := os.path.dirname(path):
        yield path


def is_rel(path):
    return bool(path) and not os.path.isabs(path) and ".." not in path.split("/")


def is_pushed():
    """True if a branch that exists on origin now contains HEAD. All branches are fetched: this checkout may track only some."""
    git("fetch", "--quiet", "origin", "+refs/heads/*:refs/remotes/origin/*")
    live = {line.split("\trefs/heads/", 1)[1] for line in git("ls-remote", "--heads", "origin").decode().splitlines()}
    have = git("branch", "-r", "--contains", "HEAD", "--format=%(refname)").decode().split()
    return any(ref.removeprefix("refs/remotes/origin/") in live for ref in have if ref.startswith("refs/remotes/origin/"))


def job_outs(job):
    """Expected result files of a job, relative to the result root."""
    return job["outs"] if "outs" in job else [job["out"]]


def params_stem(out):
    base = os.path.basename(out)
    return base[:-5] if base.endswith(".json") else base


def load_jobs(path):
    jobs = json.load(open(path, encoding="utf-8"))
    if not isinstance(jobs, list) or not jobs:
        die("the job file must be a non-empty list")
    names, outs, stems = set(), set(), set()
    for j in jobs:
        name = j.get("name", "")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name) or name in names:
            die(f"job name {name!r}: unique, letters digits . _ -")
        cmd, env = j.get("cmd"), j.setdefault("env", {})
        if not (isinstance(cmd, list) and all(isinstance(c, str) for c in cmd) and len(cmd) > 2 and cmd[0] == "python"
                and cmd[1].startswith("scripts/") and is_rel(cmd[1])):
            die(f"{name}: cmd must be ['python', 'scripts/<x>.py', ...]")
        if ("--out" in cmd) == ("--out-dir" in cmd) or ("out" in j) == ("outs" in j) or ("--out-dir" in cmd) != ("outs" in j):
            die(f"{name}: use either '--out <placeholder>' with out, or '--out-dir <relative dir>' with outs")
        flag = "--out-dir" if "outs" in j else "--out"
        if flag == cmd[-1] or cmd.count(flag) != 1:
            die(f"{name}: cmd needs '{flag} <value>' once")
        files = job_outs(j)
        if not isinstance(files, list) or not files or not all(isinstance(f, str) for f in files):
            die(f"{name}: outs must be a non-empty list of files")
        for out in files:
            if not is_rel(out) or os.path.normpath(out) in outs:
                die(f"{name}: out must be a unique relative path ({out!r})")
            outs.add(os.path.normpath(out))
        if "outs" in j:
            d = cmd[cmd.index("--out-dir") + 1]
            if not is_rel(d):
                die(f"{name}: --out-dir must be a relative directory")
            for out in files:
                if os.path.normpath(d) not in (".", *parents(os.path.normpath(out))):
                    die(f"{name}: {out!r} in outs is not inside --out-dir {d!r} (outs include the directory)")
        if "--save-params" in cmd:
            i = cmd.index("--save-params") + 1
            if i == len(cmd) or not is_rel(cmd[i]):
                die(f"{name}: --save-params must be a relative directory")
            for stem in map(params_stem, files):   # fetch puts all parameter files into one directory
                if stem in stems:
                    die(f"{name}: two jobs with --save-params have the result file name {stem!r}")
                stems.add(stem)
        if not isinstance(j.get("sec"), (int, float)):
            die(f"{name}: sec (expected seconds) is missing")
        bad = [k for k, v in env.items() if k in RESERVED_ENV or k.startswith("KAGGLE") or not isinstance(v, str)]
        if bad:
            die(f"{name}: env keys {bad} are reserved or not strings")
        names.add(name)
    return jobs


def embedded_files(jobs):
    """src/**/*.py plus the job scripts and the sibling scripts they import, from the committed tree."""
    tracked = set(git("ls-tree", "-r", "--name-only", "HEAD", "src", "scripts").decode().splitlines())
    files = {f: git("cat-file", "blob", f"HEAD:{f}") for f in tracked if f.startswith("src/") and f.endswith(".py")}
    todo = [c for j in jobs for c in j["cmd"] if c.startswith("scripts/") and c.endswith(".py")]
    while todo:
        f = todo.pop()
        if f in files:
            continue
        if f not in tracked:
            die(f"{f} is not in the committed tree")
        files[f] = git("cat-file", "blob", f"HEAD:{f}")
        for n in ast.walk(ast.parse(files[f])):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module] if isinstance(n, ast.ImportFrom) else []
            todo += [s for s in (f"scripts/{m}.py" for m in mods if m) if s in tracked]
    return files


def build(kernel, jobs_file, kernel_sources=(), lane="gpu"):
    if git("status", "--porcelain", "--untracked-files=all", "--", "src", "scripts").strip():
        die("uncommitted changes in src/ or scripts/: commit first")
    if not is_pushed():
        die("HEAD is not contained in any branch on origin: push first, so that the recorded commit can be found again")
    prov = from_source("scripts/run_phase1_recipe_sweep.py", "host_provenance")()
    prov["GIT_DIRTY"] = "0"   # src/ and scripts/ are clean (checked above) and the files come from HEAD
    jobs = load_jobs(jobs_file)
    for j in jobs:
        if "--save-params" in j["cmd"]:
            i = j["cmd"].index("--save-params") + 1
            j["cmd"][i] = f"{RESULTS}/{j['cmd'][i]}"
        j["env"] = {**j["env"], **prov, "KAGGLE_RUN": kernel}
    files = embedded_files(jobs)
    runner = from_source("scripts/kaggle_t025.py", "RUNNER")
    files["runner.py"] = runner.replace("/kaggle/working", RESULTS).encode()
    files["jobs.json"] = json.dumps(jobs).encode()

    write = ["import base64, os"]
    for f, data in sorted(files.items()):
        path = "/tmp/code/" + f
        write.append(f"os.makedirs({os.path.dirname(path)!r}, exist_ok=True); open({path!r}, 'wb').write(base64.b64decode({base64.b64encode(data).decode()!r}))")
    pins, install = (CPU_PINS, CPU_INSTALL) if lane == "cpu" else (PINS, INSTALL)
    head = dict(INSTALL=install, RESULTS=RESULTS, LANE=lane, KERNEL=kernel, COMMIT=prov["GIT_COMMIT"])
    cells = ["\n".join(f"{k} = {v!r}" for k, v in head.items()) + SETUP_CELL,
             ENV_CELL,
             f"sh(VPY, '-c', {CHECK!r}, {json.dumps(pins)!r}, {lane!r})",
             "\n".join(write),
             RUN_CELL]
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c.splitlines(True)} for c in cells],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
    meta = {"id": f"{USER}/dpod-{kernel}", "title": f"DPOD {kernel}", "code_file": "run.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true" if lane == "gpu" else "false",
            "enable_tpu": "false", "enable_internet": "true", **({"machine_shape": "NvidiaTeslaT4"} if lane == "gpu" else {}),
            "dataset_sources": [], "competition_sources": [], "kernel_sources": list(kernel_sources)}
    kdir = os.path.join(KROOT, kernel)
    os.makedirs(kdir, exist_ok=True)
    for fn, obj in (("run.ipynb", nb), ("kernel-metadata.json", meta), ("jobs.json", jobs)):
        with open(os.path.join(kdir, fn), "w") as f:
            json.dump(obj, f, indent=1)
    print(f"built {kdir} ({lane}): {len(jobs)} jobs, {len(files) - 2} source files, {os.path.getsize(os.path.join(kdir, 'run.ipynb'))} bytes, "
          f"commit {prov['GIT_COMMIT'][:8]}")


def kaggle(*args):
    """Kaggle CLI in Docker -> (exit code, output)."""
    common = git("rev-parse", "--path-format=absolute", "--git-common-dir").decode().strip()
    cred = os.path.join(os.path.dirname(common), "kaggle.json")
    if not os.path.isfile(cred):   # docker would create a directory at a missing mount source
        die(f"no credential file {cred}")
    r = subprocess.run(["docker", "run", "--rm", "--cpus", "2", "--memory", "4g", "-e", "HOME=/tmp", "-e", "KAGGLE_CONFIG_DIR=/cfg",
                        "-v", f"{cred}:/cfg/kaggle.json:ro", "-v", "dpod-kaggle-venv:/venv:ro", "-v", f"{REPO}:/work", "-w", "/work",
                        "python:3.12-slim", "/venv/bin/kaggle", *args], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def push(kernel):
    rc, out = kaggle("kernels", "push", "-p", f"{KROOT}/{kernel}")
    print(out.strip())
    if rc or "successfully pushed" not in out:   # the CLI exits 0 on "Kernel push error"
        die("push failed")


def status(kernel):
    """-> (state in lower case, raw CLI output)."""
    rc, out = kaggle("kernels", "status", f"{USER}/dpod-{kernel}")
    m = re.search(r'has status "([^"]+)"', out)
    return (m.group(1).rsplit(".", 1)[-1].lower() if m and not rc else "unknown"), out.strip()


def wait(kernel, limit_min):
    t0 = time.time()
    while True:
        state, out = status(kernel)
        print(f"{time.strftime('%H:%M:%S')} {state} ({time.time() - t0:.0f}s)", flush=True)
        if state == "complete":
            return 0
        if state == "error" or state.startswith("cancel"):
            print(out)
            return 1
        if state == "unknown":
            print(out[-500:])
        if time.time() - t0 >= limit_min * 60:
            print(f"time limit of {limit_min} min reached; the kernel was not stopped")
            return 2
        time.sleep(60)


def write_sums(directory):
    """SHA256SUMS over every parameter file in the directory (several kernels may be fetched into one); check: sha256sum -c SHA256SUMS."""
    lines = []
    for name in sorted(n for n in os.listdir(directory) if n.endswith(".pkl")):
        with open(os.path.join(directory, name), "rb") as f:
            lines.append(f"{hashlib.file_digest(f, 'sha256').hexdigest()}  {name}\n")
    with open(os.path.join(directory, "SHA256SUMS"), "w") as f:
        f.writelines(lines)


def fetch(kernel, dest):
    jobs = json.load(open(os.path.join(KROOT, kernel, "jobs.json")))
    raw = os.path.join(KROOT, kernel, "out")
    shutil.rmtree(raw, ignore_errors=True)
    os.makedirs(raw)
    rc, out = kaggle("kernels", "output", f"{USER}/dpod-{kernel}", "-p", raw, "--force")
    if rc:
        die(out[-2000:])
    got = os.path.join(raw, "files")
    bundle = os.path.join(raw, "bundle.tar.gz")
    if os.path.exists(bundle):
        with tarfile.open(bundle) as tf:
            tf.extractall(got, filter="data")
    else:
        print("no bundle.tar.gz in the kernel output")

    def copy(src, rel):
        if not os.path.exists(src):
            return False
        os.makedirs(os.path.dirname(os.path.join(dest, rel)), exist_ok=True)
        shutil.copy(src, os.path.join(dest, rel))
        return True

    copy(os.path.join(raw, f"dpod-{kernel}.log"), f"logs/kernel_{kernel}.log")
    if not copy(os.path.join(got, "kernel_env.json"), f"logs/kernel_env_{kernel}.json"):
        print("no kernel_env.json in the bundle (kernel built before 2026-12-26, or it failed early)")
    missing, n_out, n_par = [], 0, 0
    for j in jobs:
        for out in job_outs(j):
            n_out += 1
            if not copy(os.path.join(got, out), out):
                missing.append(out)
            if "--save-params" in j["cmd"]:
                d = os.path.join(got, os.path.relpath(j["cmd"][j["cmd"].index("--save-params") + 1], RESULTS))
                found = sorted(glob.glob(os.path.join(glob.escape(d), glob.escape(params_stem(out)) + "__*.pkl")))
                for f in found:
                    copy(f, "params/" + os.path.basename(f))
                n_par += len(found)
                if not found:
                    missing.append(f"parameters of {out}")
        copy(os.path.join(got, "logs", j["name"] + ".log"), f"logs/{j['name']}.log")
    if n_par:
        write_sums(os.path.join(dest, "params"))
    n_missing = sum(not m.startswith("parameters of ") for m in missing)
    print(f"fetched {n_out - n_missing}/{n_out} result files and {n_par} parameter files -> {dest}")
    for m in missing:
        print("missing:", m)
    return 1 if missing else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "push", "wait", "status", "fetch"):
        p = sub.add_parser(name)
        p.add_argument("--kernel", required=True)
        if name == "build":
            p.add_argument("--jobs", required=True)
            p.add_argument("--kernel-source", action="append", default=[], metavar="USER/SLUG")
            p.add_argument("--lane", choices=["gpu", "cpu"], default="gpu")
        if name == "wait":
            p.add_argument("--limit-min", type=float, default=720)
        if name == "fetch":
            p.add_argument("dir")
    a = ap.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,40}[a-z0-9]", a.kernel):   # must equal the slug Kaggle derives from the title
        die("--kernel: lower-case letters, digits, '-'")
    jobs_file = os.path.abspath(a.jobs) if a.cmd == "build" else None
    dest = os.path.abspath(a.dir) if a.cmd == "fetch" else None
    os.chdir(REPO)
    if a.cmd == "build":
        build(a.kernel, jobs_file, a.kernel_source, a.lane)
    elif a.cmd == "push":
        push(a.kernel)
    elif a.cmd == "wait":
        sys.exit(wait(a.kernel, a.limit_min))
    elif a.cmd == "status":
        print(status(a.kernel)[1])
    else:
        sys.exit(fetch(a.kernel, dest))


if __name__ == "__main__":
    main()
