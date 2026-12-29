# 13 — Optimal Hardware Configurations

| Workload Goal | Recommended Configuration | Evidence |
| :--- | :--- | :--- |
| **Minimum Memory** | `Uniform_INT4_Sim` / `GGUF Q4_K_M` + `KIVI` 2-bit KV | `6.3048 MB` (8x smaller than FP32) |
| **Maximum Speed (CPU)** | `SVD_LowRank_50pct` (with LoRA healing) or `Dynamic_INT8` | `17.193 ms` / `20.281 ms` P50 |
| **Balanced Quality + Memory** | `Adaptive_Mixed_INT4_INT8` | `7.881 MB`, `MSE = 0.001397` (-15.4% vs INT4) |
| **Minimum Energy / Mobile** | `Q4_K_M` + `TokenSkip` + DVFS cap | **NOT EXPERIMENTALLY VERIFIED** on this host |
