# PC compute lane (owner's PC, WSL), rebuilt 2026-12-22

Phase-1 training runs on the owner's PC through `scripts/pc/dpod_pc.sh`, not on the VPS. The old environment (distro
Ubuntu-22.04, `~/dpodvenv`, `~/dpod-epa`) no longer exists. Plan task p0b of "Phase 1 recovery (rev. 3)".

## Usage rules

* **One GPU job at a time.** `run --gpu` jobs queue on `flock /root/dpod/gpu.lock`.
* **At most 12 CPU threads in total.** `run` refuses a job beyond that. A GPU job is pinned to 2 host threads
  (`DPOD_GPU_THREADS`), so CPU jobs can use 10 while a GPU job is queued or running, 12 otherwise.
* **The owner's setting is enforced by `run`** (first line of `jobd pc`, no override): `unavailable` or a state that cannot
  be read refuses every job; `half` refuses `--gpu` and allows **8** CPU threads in total (keep RAM at about 17 GB or less;
  not enforced by the script); `available` as above.
* **nice 10** for every job.
* On the PC write only under `/root/dpod`. Never touch the other directories in `/root` or anything on the Windows side.
  Jobs get `HOME`, `TMPDIR` and the caches inside `/root/dpod`.
* The GPU is shared with the owner's desktop (4.1-4.4 of 8 GB already in use), hence
  `XLA_PYTHON_CLIENT_PREALLOCATE=false` and `XLA_FLAGS=--xla_gpu_autotune_level=0` on GPU jobs.

## Commands (from the repo root, on the VPS)

```bash
bash scripts/pc/dpod_pc.sh probe
bash scripts/pc/dpod_pc.sh install                       # venv + code of HEAD
bash scripts/pc/dpod_pc.sh run NAME --gpu -- python scripts/run_epa_mini.py ... --out /root/dpod/out/DIR/NAME.json
bash scripts/pc/dpod_pc.sh run NAME --cpu 3 -- CMD...
bash scripts/pc/dpod_pc.sh status [NAME]                 # queued / running / done rc=N / dead
bash scripts/pc/dpod_pc.sh pull out/DIR LOCAL_DIR
bash scripts/pc/dpod_pc.sh push LOCAL_DIR out/DIR        # DIR new or empty, under /root/dpod; check sha256 afterwards
bash scripts/pc/dpod_pc.sh stop [NAME]                   # without NAME: every active dpod job
```

* Address: `tailscale status` entry of `desktop-4ksitl5` (100.120.92.113 on 2026-12-22); override with `DPOD_PC`.
  Login `sigure`, key `~/.ssh/id_ed25519_pc`; the script is sent on stdin to `wsl -d Ubuntu-24.04 -- bash -s`.
* `run` uses the committed tree of HEAD (`src scripts tests docs/experiments/MODEL_REGISTRY.yaml`), uploaded to
  `/root/dpod/code/<short-sha>` if missing. Uncommitted changes are not sent. The job's `GIT_COMMIT`, `GIT_DIRTY=0` and
  `EVALUATOR_COMMIT` are set from that commit, so result files carry real provenance without a `.git` on the PC.
* Logs: `/root/dpod/logs/NAME.log` (the previous run of the same name is kept as `.log.prev`). The last line of a finished
  job gives `rc` and `wall_seconds`, counted from the moment a GPU job gets the lock.

## Machine and installed versions

DESKTOP-4KSITL5, WSL 3.0.5 distro Ubuntu-24.04, 16 logical CPUs (8 cores), 35 GB RAM, about 600 GB disk free,
NVIDIA GeForce RTX 3060 Ti 8 GB (driver 610.88). `/root/dpod` takes 9.8 GB.

| package | version |
|---|---|
| python | 3.12.3 |
| jax / jaxlib / jax-cuda12-plugin | 0.12.1 |
| flax | 0.12.12 |
| optax | 0.2.9 |
| craftax | 1.7.0 |
| numpy | 2.5.5 |
| xgboost-cpu (added 2026-12-24, TASK-046 E1 tree arms; `probe` does not list it) | 3.5.0 |

`jax`, `flax`, `optax`, `craftax` and `numpy` are pinned to the versions recorded by the TASK-20261125-041 runs (which used
Python 3.12.11). `gymnax` and `chex` are not installed; nothing in `src`, `scripts` or `tests` imports them.

## Checks and timings (2026-12-22)

Code: commit `2c9c719` of branch `recov/pc-runner` (`src/` and `tests/` identical to `3770ee3`), `code_sha256` `2484f3aeaa0f`.

| run | where | env steps | train_seconds | job wall | reward_pct | score_pct |
|---|---|---|---|---|---|---|
| `python -m unittest tests.test_epa_harness tests.test_epa_dyna` | GPU | - | - | 1154 s | 35 tests OK | - |
| GRU-TP smoke | GPU | 98,304 | 87 s | 169 s | 19.11 | 3.10 |
| GRU-TP control, seed 7190 | GPU | 999,424 | **341 s** | **422 s** | **50.73** | 21.84 |
| GRU-TP control, seed 7190 | CPU, 3 threads | 999,424 | **1055 s** | **1128 s** | **50.44** | 19.35 |

* The controls are **diagnostics for timing only**: role `diag`, protocol label `diag-pc-timing`, no gate id, one seed, not
  ingested or aggregated anywhere. Result files stay on the PC in `/root/dpod/out/p0b/`.
* Comparison: GRU-TP (`C0` in `docs/experiments/2026-11-25_dyna_g12/results/S1`) gave 48.76 +- 0.76 on tuning seeds
  7100-7103 (single seeds 47.4-50.9; `train_seconds` 503-673 s on the same GPU in the old environment). Both diag values lie
  inside that per-seed range. One seed does not show a difference.
* Recipe: `arm ppo_gru`, `arm_kwargs {"ln": true, "skip": true, "tp_coef": 1.0}`, config of `C0__s7100.json`
  (64 envs x 64 steps, 4 epochs x 8 minibatches, lr 1e-3, 256 eval envs).
* The CPU control ran at the same time as the smoke and the GPU control, on other physical cores (CPUs 0,2,4; GPU jobs
  on 13,15). Other projects' processes were running on the PC (load 2-4.5).
* The unit tests are slow as a GPU job (19 min); they were not timed in any other configuration.

## Limits

* Detached jobs survive the end of the SSH session (verified). Not tested: whether they survive if nothing else keeps the
  WSL distro running (it had been up 14 days). A distro or PC restart kills jobs; `status` then shows `dead`.
* `run_epa_mini.py` writes its result file after each seed and has no mid-seed checkpoint.
