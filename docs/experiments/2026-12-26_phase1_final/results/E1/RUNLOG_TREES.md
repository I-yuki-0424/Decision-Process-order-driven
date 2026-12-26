# E1 tree arms X0 / X1 on Kaggle CPU (TASK-048 b5)

Kernels `bfloat16/dpod-t048-trees-s7400` to `-s7403` (`--lane cpu`, commit `01383165`, clean tree), job files `jobs/t048-e1x-s<seed>.json`.
The task and README section 4 differ on the kernel names (`t048-trees-*` and `t048-e1x-*`); the names of the task were used.
Logs: seeds 7400-7401 from `dpod-t046-e1log`, 7402-7403 from `dpod-t048-e1log`; the manifest sha256 of each result equals that of its log record.
All eight files: `result_schema.validate` empty, `git_dirty` false. Settings as registered (xgboost-cpu 3.5.0, 3 threads), no tuning.
**X1 is "P5: admissible (owner ruling 2026-12-26)".** Diagnostics, no gate. The 4-seed decision is not taken here.

## Seeds 7400-7401: old (PC) and new (Kaggle)

Headline range (last 30 %).

| seed | arm | metric (line) | old PC | new Kaggle | new - old |
|---|---|---|---|---|---|
| 7400 | X0 | success accuracy (>= 0.95) | 0.9920 | 0.9920 | +0.0000 |
| 7400 | X0 | reward MSE ratio (<= 0.30) | 0.3814 | 0.3814 | +0.0000 |
| 7400 | X0 | inventory + intrinsics exact (>= 0.80) | 0.8890 | 0.8890 | +0.0000 |
| 7400 | X0 | success recall (>= 0.95) | 0.9889 | 0.9889 | +0.0000 |
| 7400 | X1 | success accuracy (>= 0.95) | 0.9918 | 0.9918 | +0.0000 |
| 7400 | X1 | reward MSE ratio (<= 0.30) | 0.1652 | 0.1652 | +0.0000 |
| 7400 | X1 | inventory + intrinsics exact (>= 0.80) | 0.8914 | 0.8914 | +0.0000 |
| 7400 | X1 | success recall (>= 0.95) | 0.9879 | 0.9879 | +0.0000 |
| 7401 | X0 | success accuracy (>= 0.95) | 0.9893 | 0.9893 | +0.0000 |
| 7401 | X0 | reward MSE ratio (<= 0.30) | 0.3758 | 0.3758 | +0.0000 |
| 7401 | X0 | inventory + intrinsics exact (>= 0.80) | 0.8919 | 0.8919 | +0.0000 |
| 7401 | X0 | success recall (>= 0.95) | 0.9850 | 0.9850 | +0.0000 |
| 7401 | X1 | success accuracy (>= 0.95) | 0.9923 | 0.9923 | +0.0000 |
| 7401 | X1 | reward MSE ratio (<= 0.30) | 0.1746 | 0.1746 | +0.0000 |
| 7401 | X1 | inventory + intrinsics exact (>= 0.80) | 0.8946 | 0.8946 | +0.0000 |
| 7401 | X1 | success recall (>= 0.95) | 0.9889 | 0.9889 | +0.0000 |

## All four seeds (Kaggle)

| metric | arm | 7400 | 7401 | 7402 | 7403 |
|---|---|---|---|---|---|
| success accuracy (>= 0.95) | X0 | 0.9920 | 0.9893 | 0.9958 | 0.9959 |
| success accuracy (>= 0.95) | X1 | 0.9918 | 0.9923 | 0.9961 | 0.9939 |
| reward MSE ratio (<= 0.30) | X0 | 0.3814 | 0.3758 | 0.3862 | 0.3970 |
| reward MSE ratio (<= 0.30) | X1 | 0.1652 | 0.1746 | 0.1632 | 0.1924 |
| inventory + intrinsics exact (>= 0.80) | X0 | 0.8890 | 0.8919 | 0.8872 | 0.8875 |
| inventory + intrinsics exact (>= 0.80) | X1 | 0.8914 | 0.8946 | 0.8881 | 0.8892 |
| success recall (>= 0.95) | X0 | 0.9889 | 0.9850 | 0.9961 | 0.9956 |
| success recall (>= 0.95) | X1 | 0.9879 | 0.9889 | 0.9946 | 0.9917 |

## Run time and saved models

| file | fit + predict (h) | model file (MB) |
|---|---|---|
| X0__s7400 | 2.03 | 12.8 |
| X0__s7401 | 2.00 | 12.8 |
| X0__s7402 | 2.00 | 12.6 |
| X0__s7403 | 1.94 | 12.7 |
| X1__s7400 | 2.50 | 11.3 |
| X1__s7401 | 2.44 | 11.4 |
| X1__s7402 | 2.44 | 11.4 |
| X1__s7403 | 2.37 | 11.4 |

No model file is above 100 MB, so none is compressed further. Models: `output/phase1/final_t048/E1/params/` (LFS); `params/SHA256SUMS` here lists them.
