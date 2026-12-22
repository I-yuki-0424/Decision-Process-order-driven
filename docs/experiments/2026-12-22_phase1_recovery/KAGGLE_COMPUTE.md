# Kaggle compute for Phase 1 (checked 2026-12-22)

## Status: Kaggle does not work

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

## Facts established

| item | value |
|---|---|
| injected variable names | none observed (command never started). The broker table says `KAGGLE_KEY`, `KAGGLE_USERNAME` once a record passes |
| CLI version | kaggle 1.7.4.5 (docker volume `dpod-kaggle-venv`, image `python:3.12-slim`), checked with `--network none` |
| smoke wall-time | not measured |
| weekly GPU quota remaining | not obtained |
| earlier capacity (TASK-028, 2026-10-25) | two GPU kernels in parallel (2 x T4 each); 28 runs (4 seeds per config) returned 28/28 in about 1 h 47 min wall (planned 2-2.3 h). Source: `../2026-10-25_data_scaling_reuse/RESULTS.md`, `README.md` |

## Command sequence after the fix (option A) - NOT YET RUN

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

## Rules

* Kernels are private.
* A `src/` change reaches Kaggle only after the kernel is rebuilt.
* Final runs are built from a clean commit.
* Never print the credential or write it to a file. The `kaggle.json` in the repo checkout is stale (401); do not use it.
