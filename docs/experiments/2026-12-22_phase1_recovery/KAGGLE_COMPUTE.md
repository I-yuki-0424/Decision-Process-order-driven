Lane status: WORKS

# Kaggle compute (verified 2026-12-23, TASK-046 k1)

**Update 2026-12-26 (TASK-047):** the lane still works. Four kernels, 24 jobs, no failure. Two kernels ran in parallel (`t047-s1b`, `t047-s1c`). 2.75 session hours in total; the quota read 29.35 h left after the
first stage-1 kernel (0.65 h) and was not read again. Next refresh 2027-01-02 00:00 UTC. The broker record `kaggle/main` is still refused.

The owner regenerated the Kaggle token (legacy `{username, key}` file, user `bfloat16`). It replaced the stale `kaggle.json`
of the main checkout (`/mnt/data/projects/Decision-Process-order-driven/kaggle.json`, mode 600, gitignored). The API accepts
it, and one smoke kernel built by `scripts/kaggle_predab.py` ran two jobs on 2 x T4 and returned both result files.

The broker record `kaggle/main` was **not** changed. It stays refused (`bad_token_format`, see History) until the owner
replaces it. The Kaggle lane does not use the broker.

## Verified sequence (from the repo root of any checkout or worktree; VPS)

```bash
# API check (exit 0 = token accepted)
docker run --rm --cpus 2 --memory 4g -e HOME=/tmp -e KAGGLE_CONFIG_DIR=/cfg \
  -v /mnt/data/projects/Decision-Process-order-driven/kaggle.json:/cfg/kaggle.json:ro \
  -v dpod-kaggle-venv:/venv:ro -v $PWD:/work -w /work python:3.12-slim /venv/bin/kaggle kernels list --mine

# Smoke (commit src/ and scripts/ first; the builder refuses otherwise)
D=docs/experiments/2026-12-22_phase1_recovery/kaggle_smoke
python3 scripts/kaggle_predab.py build --kernel t046-smoke --jobs $D/jobs.json
python3 scripts/kaggle_predab.py push  --kernel t046-smoke
python3 scripts/kaggle_predab.py wait  --kernel t046-smoke --limit-min 40   # one status check per minute
python3 scripts/kaggle_predab.py fetch --kernel t046-smoke $D
```

* The job-file format and the exit codes are in the docstring of `scripts/kaggle_predab.py`. Run long `wait` calls through
  jobd with `wait=false`.
* Do not add `--user` to the docker command: Docker on the VPS is rootless, so container root is the host user, and another
  uid cannot read the 600 credential.
* The CLI exits 0 on "Kernel push error"; `push` checks for the success message instead.

## Using another kernel's output (E1 transition logs, TASK-046)

Kernel `bfloat16/dpod-t046-e1log` (private) holds the two transition logs as `translog_s7400.tar` and `translog_s7401.tar` (members
`s<seed>/*.npy` and `manifest.json`; the sha256 of every array is in the manifest and in `results/E1/translog__s<seed>.json`).
A W task mounts them with `--kernel-source` (repeatable; the kernel must belong to the same account):

```bash
python3 scripts/kaggle_predab.py build --kernel t046-w0 --jobs JOBS.json --kernel-source bfloat16/dpod-t046-e1log
```

The job script finds and unpacks the tar; search for it, because the depth below `/kaggle/input` depends on Kaggle:

```python
import glob, tarfile
from src.pipeline.epa_translog import TransLog

(tar,) = glob.glob(f"/kaggle/input/**/translog_s{seed}.tar", recursive=True)   # /kaggle/input/dpod-t046-e1log/... expected
with tarfile.open(tar) as tf:
    tf.extractall("/tmp/translog", filter="data")
log = TransLog(f"/tmp/translog/s{seed}", verify=True)   # checks every sha256
```

The W0/W1 runs (kernel `dpod-t046-wv3`, 2026-12-24) read the logs this way and verified every sha256. The same logs are on the PC under `/root/dpod/out/t046/translog/s<seed>`.
A push of `t046-e1log` would replace the output: do not reuse that kernel name.

## Versions

| item | value |
|---|---|
| Kaggle CLI (VPS) | kaggle 1.7.4.5, docker volume `dpod-kaggle-venv`, image `python:3.12-slim` |
| Kaggle system python | 3.13.16 (not used for jobs) |
| job python | 3.12.3 (`uv venv --python 3.12`, found `/usr/bin/python3.12`), the same as the PC lane |
| jax / jaxlib / jax-cuda12-plugin | 0.12.1 |
| flax / optax / craftax / numpy | 0.12.12 / 0.2.9 / 1.7.0 / 2.5.5 (all as on the PC; no difference to note) |
| GPU | 2 x Tesla T4 |

* The kernel aborts if the imported versions differ from this table or if it does not get two T4.
* CLI 1.7.4.5 does not send `machine_shape`, so the GPU is Kaggle's default. It was 2 x T4 in the smoke. If that default
  changes, the kernel aborts, and pushing then needs a newer CLI (2.2.6 has `--accelerator`).
* `XLA_FLAGS` is empty on Kaggle. PC GPU jobs set `--xla_gpu_autotune_level=0` (recorded per result file in
  `provenance.xla_flags`). A job's `env` can set it if two lanes must match.

## Smoke result (diagnostics only: role `diag`, one seed, not ingested, no gate id)

Kernel `bfloat16/dpod-t046-smoke` (private), commit `2232b1c7`, `code_sha256` `c80e0a12061b`. Files in `kaggle_smoke/`.

| job | protocol | env steps | train_seconds | job wall | reward_pct | score_pct |
|---|---|---|---|---|---|---|
| `gru_tp__s7190` (GPU 0) | diag-kaggle-smoke | 98,304 | 98.6 s | 197 s | 19.74 | 3.17 |
| `oracle_h1__s7190` (GPU 1, `im_h=1`, `im_envs=8192`) | oracle-diag-smoke | 98,304 (+180,224 simulator) | 171.2 s | 254 s | 22.67 | 3.80 |

The oracle arm uses the simulator at training time: upper-bound control only.

Extrapolation to 999,424 steps (10.17 x the updates):

* Linear scaling of `train_seconds` gives about 1,000 s (GRU-TP) and 1,740 s (oracle h1) per seed. These are **upper
  bounds**: `train_seconds` includes the one-time XLA compilation, which one short run cannot separate.
* For comparison, not measured here: GRU-TP took 87 s for 98,304 steps and 341 s for 999,424 steps on the PC
  (`PC_COMPUTE.md`), and about 390 s for 1M steps on one Kaggle T4 in TASK-027 (older package versions). No 1M-step
  oracle h1 time exists for this lane.

## Timings, parallelism, quota

* Push at 22:46 JST, **queued about 28 min**, then running about 7 min, complete at 23:22. Queue time is outside our
  control; plan for it.
* Kernel wall about 385 s: dependency install about 95 s, both jobs 274 s.
* Parallelism: this check ran **one** kernel with two jobs (one per T4). Two kernels in parallel were used earlier
  (TASK-028, 2026-10-25: 28 runs in about 1 h 47 min); at most 2 GPU sessions at once. Not re-tested here.
* Weekly GPU quota, read 2026-12-23 23:22 JST after the smoke: **30 h total, 0.11 h used, 29.89 h left**, refresh
  2026-12-26 00:00 UTC (Saturday 09:00 JST). The 0.11 h matches the kernel's wall time, so one 2 x T4 kernel costs its
  wall hours once.
* CLI 1.7.4.5 has no quota command. It was read with a throwaway kaggle 2.2.6 (installed into the container's `/tmp`):

```bash
docker run --rm --cpus 2 --memory 4g -e HOME=/tmp -e KAGGLE_CONFIG_DIR=/cfg \
  -v /mnt/data/projects/Decision-Process-order-driven/kaggle.json:/cfg/kaggle.json:ro -w /tmp python:3.12-slim \
  sh -c 'pip install -q --target /tmp/kg kaggle==2.2.6 && PYTHONPATH=/tmp/kg /tmp/kg/bin/kaggle quota'
```

## Rules

* Kernels are private. No paid resource.
* A `src/` or `scripts/` change reaches Kaggle only after a commit and a rebuild.
* The key never goes into a kernel, a log, a commit or a command line. Do not print `kaggle.json`.

## History: findings of 2026-12-22 (superseded)

### Status (2026-12-22): Kaggle does not work

The credential broker refuses the record `kaggle/main` before any command starts. No Kaggle command ran, no kernel was built or
pushed, and there is **no smoke result**. The required check (`kaggle kernels list --mine` through the broker exits 0) is **not met**.

### What was called and what came back

Broker MCP tool `run` (`mcp__claude_ai_NKCS__credential-broker_run`), unprivileged, `token: ["kaggle/main"]`,
`operator_instruction: "TOKEN name: kaggle/main"`, command:

```sh
env | grep -o '^KAGGLE[A-Z_]*'; echo "---"; id -un; docker volume ls -q 2>&1 | grep -c dpod-kaggle-venv
```

Returned, verbatim:

```json
{"status":"failed","job_id":"a846ecb2-70a1-4bb7-a4c5-10a38246b2fa","audit_id":996,"reason":"token:bad_token_format(no known prefix, 37 chars)"}
```

No other credential, record or route was tried.

### Cause

The record exists, but its value fails the broker's format check. `MCP-credential-broker/shared/systems.ts` (checkout `53c09ae`)
accepts for `kaggle/<name>` only a 32-character lower-case hex key (`/^[0-9a-f]{32}$/`), with the Kaggle username in the ID field.
The stored value is 37 characters long.

Inference, not verified (the value is never visible): 37 characters is the length of a new-style Kaggle API token
(`KGAT_` + 32 hex). The broker has no rule for that form, and it only injects `KAGGLE_KEY` + `KAGGLE_USERNAME`.

### What the owner can do (either one)

* **A, no code change (shortest):** on Kaggle, Settings > API, create a *legacy* API key (the `kaggle.json` download). In the vault
  set `kaggle/main` to the 32-character `key` as the value and the `username` as the ID. The CLI already installed (1.7.4.5) uses it.
* **B, keep the new token:** change `shared/systems.ts` in MCP-credential-broker so that `kaggle/*` also accepts that token form
  and injects it as `KAGGLE_API_TOKEN`, then deploy the broker. CLI 1.7.4.5 cannot use `KAGGLE_API_TOKEN` (its bundled SDK says so
  in `kagglesdk/kaggle_http_client.py`), so `kaggle` must also be upgraded to 2.x inside the volume `dpod-kaggle-venv`.

### Facts established

| item | value |
|---|---|
| injected variable names | none observed (command never started). The broker table says `KAGGLE_KEY`, `KAGGLE_USERNAME` once a record passes |
| CLI version | kaggle 1.7.4.5 (docker volume `dpod-kaggle-venv`, image `python:3.12-slim`), checked with `--network none` |
| smoke wall-time | not measured |
| weekly GPU quota remaining | not obtained |
| earlier capacity (TASK-028, 2026-10-25) | two GPU kernels in parallel (2 x T4 each); 28 runs (4 seeds per config) returned 28/28 in about 1 h 47 min wall (planned 2-2.3 h). Source: `../2026-10-25_data_scaling_reuse/RESULTS.md`, `README.md` |

### Command sequence after the fix (option A) - NOT YET RUN

Written from the code; none of it has been executed. Replace this section with the verified sequence once the check passes.
`<repo>` is the checkout to build from. Whether the broker's unprivileged user can read it and use Docker is also unverified.

**1. Check (broker `run`, `cwd=<repo>`, `token=["kaggle/main"]`, the owner's words as `operator_instruction`):**

```sh
env | grep -o '^KAGGLE[A-Z_]*'          # names only, never values
docker run --rm --cpus 2 --memory 4g -e KAGGLE_USERNAME -e KAGGLE_KEY -v dpod-kaggle-venv:/venv:ro \
  python:3.12-slim /venv/bin/kaggle kernels list --mine
```

**2. Build the smoke kernel (no credential; needs git and numpy).** The TASK-028 builder fits, so no new builder is needed. Its
`S1M` config equals the Dyna S1 control `C0__s7100.json`; only the step count is overridden to 100k. `--diag` sets role `diag`
(it also saves the final parameters).

```sh
SWEEP_MODULE=run_t028_sweep KERNEL_ROOT=kaggle_kernel_t028 python3 -c '
import sys; sys.path.insert(0, "scripts"); import kaggle_t025 as k
k.sw.CONFIGS["S1M"]["steps"] = 100_000
sys.argv = ["kaggle_t025.py", "build", "--kernel", "pkb-smoke", "--stage", "SMOKE", "--configs", "S1M", "--seeds", "7191", "--diag"]
k.main()'
```

It writes `kaggle_kernel_t028/pkb-smoke/` (gitignored): private kernel `bfloat16/dpod-pkb-smoke`, GPU T4. The builder hardcodes
the owner `bfloat16`; this must match the username of the record.

**3. Push, status, fetch (broker `run` as in step 1).**

```sh
K="docker run --rm --cpus 2 --memory 4g --user $(id -u):$(id -g) -e HOME=/tmp -e KAGGLE_USERNAME -e KAGGLE_KEY \
  -v dpod-kaggle-venv:/venv:ro -v $PWD:/work -w /work python:3.12-slim /venv/bin/kaggle"
$K kernels push -p kaggle_kernel_t028/pkb-smoke
$K kernels status bfloat16/dpod-pkb-smoke
$K kernels output bfloat16/dpod-pkb-smoke -p kaggle_kernel_t028/pkb-smoke/out --force
```

**4. Accept the smoke** if `kaggle_kernel_t028/pkb-smoke/out/output/phase1/scaling_t028/SMOKE/S1M__s7191.json` parses and has
`git_commit` and `provenance`. It is a diagnostic (role `diag`, no gate id), not a result.

### Rules

* Kernels are private.
* A `src/` change reaches Kaggle only after the kernel is rebuilt.
* Final runs are built from a clean commit.
* Never print the credential or write it to a file. The `kaggle.json` in the repo checkout is stale (401); do not use it.

**2026-12-27 (TASK-20261226-048):** about 10.9 GPU session hours used (kernel wall from the logs). Last `kaggle quota` reading in the run logs: 12.99 h used / 17.01 h left (2026-12-27 09:43 JST, includes 2.46 h of TASK-047);
two later kernels (reproduction, re-evaluation; about 0.4 h) are not in it. Refresh 2027-01-02 09:00 JST. The CPU lane (`build --lane cpu`) ran the four tree kernels (X0, X1) and used no GPU quota.
GPU kernels waited about 1.8 to 3.1 h in the queue (block Z, reruns, E1).

**2026-12-29 (TASK-20261228-051):** 40 runs in two 2 x T4 kernels used 2.88 h of quota (13.59 h of 30 h left at 2026-12-29 01:07 JST, refresh 2027-01-02 09:00); queue about 1 h 45 min (the smoke kernel: about 1 h 35 min).

**2026-12-30 (TASK-20261230-052):** the smoke kernel `dpod-t052-smoke` (2 x T4, five jobs) used 0.19 h of quota (13.40 h of 30 h left at 14:15 JST, refresh 2027-01-02 09:00); queue about 3 min. The 50 runs were not pushed.
