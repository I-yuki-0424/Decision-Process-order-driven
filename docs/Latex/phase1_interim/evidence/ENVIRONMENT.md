# Environments of the runs behind the paper (TASK-20261226-048, c2)

Which run used which environment: column `lane` of [MANIFEST.csv](MANIFEST.csv). Versions are those of `provenance` in the
result files and, for TASK-048, of `logs/kernel_env_<kernel>.json` under
`docs/experiments/2026-12-26_phase1_final/results/{Z,E1,RERUN,REPRO}/`.

## 1. Kaggle job venv: block Z, E1 extension, reruns, and the GPU runs of TASK-046 and TASK-047

Lane `kaggle-t4` (tasks t046, t047, t048). Full package list: [requirements.lock](requirements.lock).

| item | value | recorded in |
|---|---|---|
| Python (job venv) | 3.12.3 | result files, kernel_env |
| jax / jaxlib | 0.12.1 / 0.12.1 | result files, kernel_env |
| CUDA plugin | jax-cuda12-plugin 0.12.1, jax-cuda12-pjrt 0.12.1 | result files, kernel_env |
| flax / optax / craftax / numpy | 0.12.12 / 0.2.9 / 1.7.0 / 2.5.5 | result files, kernel_env |
| xgboost | not installed on the GPU lane; `xgboost-cpu` 3.5.0 on the CPU lane (below) | kernel_env |
| CUDA libraries | pip wheels `nvidia-*-cu12` (cuda-runtime 12.9.79, cudnn 9.29.0.40) | kernel_env |
| CUDA version of the driver | 13.0 | kernel_env of t048 only |
| NVIDIA driver | 580.178.04 | kernel_env of t048 only |
| device | 2 x Tesla T4, one job per GPU | result files, kernel_env |
| CPU | Intel Xeon @ 2.00GHz, 4 cores | kernel_env of t048 only |
| OS | Ubuntu 24.04.4 LTS | kernel_env of t048 only |
| Kaggle image | `gcr.io/kaggle-gpu-images/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf` (build 20261117-122512) | kernel_env of t048 only |
| Kaggle system Python (not used by jobs) | 3.13.16 | kernel_env |
| `XLA_FLAGS` | empty | result files |

Lane `kaggle-cpu` (the eight tree-predictor runs X0 and X1, `t048-trees-s7400` to `s7403`): the same Python, jax, jaxlib,
flax, optax, craftax and numpy; no CUDA packages; `xgboost-cpu` 3.5.0; no GPU or driver; Intel Xeon @ 2.20GHz, 4 cores;
Ubuntu 24.04.5 LTS; image
`gcr.io/kaggle-images/python@sha256:7de5e1496c568335455c8bb1f86f5c36f0591e87e92e9aa9f0eefcd07f227c66` (build 20261117-122508).

## 2. Older lanes: craftax 1.6.1, the owner's PC, CPU

| lane | runs (MANIFEST) | Python | jax = jaxlib (CUDA plugin) | flax | optax | craftax | numpy | gymnax, chex | device; driver |
|---|---|---|---|---|---|---|---|---|---|
| `pc-rtx3060ti` | t024, part of t025 | 3.11.0rc1 | 0.10.2 (0.10.2) | 0.12.8 | 0.2.8 | 1.6.1 | 2.4.6 | 0.0.9, not recorded | RTX 3060 Ti; not recorded |
| `kaggle-t4` | part of t025, t027, t028 | 3.13.15 | 0.11.1 (0.11.1) | 0.12.10 | 0.2.8 | 1.6.1 | 2.1.3 | 0.0.8, 0.1.90 | Tesla T4; not recorded |
| `cloud-cpu` | t026 | 3.13.16 | 0.12.0 (none) | 0.12.10 | 0.2.8 | 1.6.1 | 2.5.4 | 0.0.9, not recorded | CPU, 4 cores; no GPU |
| `pc-cpu` | t043 | 3.12.3 | 0.12.1 (0.12.1 installed, CPU backend) | 0.12.12 | 0.2.9 | 1.7.0 | 2.5.5 | not installed | PC CPU; no GPU used |
| `pc-rtx3060ti` | t044 | 3.12.3 | 0.12.1 (0.12.1) | 0.12.12 | 0.2.9 | 1.7.0 | 2.5.5 | not installed | RTX 3060 Ti; 610.88 (not per run) |

`XLA_FLAGS` was `--xla_gpu_autotune_level=0` for t044 and empty for the other rows. The driver 610.88 and "not installed"
are not in the result files: they come from `docs/experiments/2026-12-22_phase1_recovery/PC_COMPUTE.md`, which describes the
PC as rebuilt on 2026-12-22.

## 3. What could not be recorded

* **Parameters** of every run before TASK-048 are not saved in the repository (`not saved` in the manifest).
* **Package lists** (`pip freeze`) exist only for the TASK-048 kernels. For all other runs only the packages named in
  `provenance` are known; requirements.lock does not describe the lanes of section 2.
* **Kaggle image id, driver and CUDA version** of the Kaggle kernels before TASK-048 (t025, t027, t028, t046, t047).
  Equal package versions do not show that the image or the driver was the same.
* **PC driver and CUDA version** of t024 and t025; the CUDA libraries of the PC lane in general.
* **CPU model and OS** of the cloud session (t026) and the OS of the PC runs, as per-run values.
* **Commands** of runs without a committed job file (t024 to t028, t043, t044) are not the typed ones: the manifest rebuilds
  them from the stored config (`command_source` starts with `rebuilt`) and checks them against it. `--out` is a new name, and
  `--save-params` and logging options are not reconstructed.

## 4. Checking and reproducing

```bash
python3 scripts/paper/build_manifest.py --check    # every hash and row recomputed, every `pass` row covered; needs git history
```

* Reproduction of block Z, training again and evaluating the saved parameters again: [REPRODUCTION.md](REPRODUCTION.md).
* Training again: `scripts/reproduce_phase1.sh ARM SEED` (block Z rows).
* Evaluation only, from saved parameters: `scripts/eval_saved_params.py`; compared with the manifest by
  `scripts/paper/reeval_summary.py`.
* Commands that start with `DPOD_POLICY_RECORD="$(cat ...)"` are run from the repository root; the file is the record of the
  policy that collected the predictor's training log.
* The lock file was checked for Linux x86_64 with `uv pip install --dry-run -r requirements.lock` in `python:3.12-slim`
  (resolution only, nothing was installed).
