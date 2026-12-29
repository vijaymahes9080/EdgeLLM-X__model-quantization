# 11 — Failure Analysis

1. **Simulated INT4 Latency**: `Uniform_INT4_Sim` (`21.457 ms`) did not beat `FP32` (`21.016 ms`) on CPU because PyTorch's simulated dequantization executes in FP32 without packed INT4 SIMD/LUT kernels (`T-MAC` / `llama.cpp`).
2. **SVD Without Recovery Training**: `SVD_LowRank_50pct` was fastest (`17.193 ms`) but had the highest MSE (`0.07541`), confirming Stage 01/02 findings that structural compression >25% requires data whitening (`SVD-LLM`) or LoRA healing.
3. **Energy Telemetry Unavailable**: Windows CPU host lacked RAPL/power-meter access; `08_ENERGY_RESULTS.csv` is honestly marked `UNAVAILABLE`.
