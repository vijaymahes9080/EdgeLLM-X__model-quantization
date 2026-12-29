# 10 — Pareto Frontier Audit

- **Verified Nondominated Points** (`05_BASELINE_AUDIT.csv`): `Dynamic_INT8` dominates on **accuracy-per-byte-per-ms** (`12.61 MB`, `MSE = 0.000108`, `P50 = 20.281 ms`) on PyTorch CPU.
- **Adversarial Finding**: `Adaptive_Mixed_INT4_INT8` is only Pareto-nondominated on `(weight_mb, output_mse)`—its `P99` latency (`55.41 ms`) is worse than `FP32` (`22.91 ms`) without packed INT4 kernels.
