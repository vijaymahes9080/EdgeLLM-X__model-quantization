# 04 — Experiment Verification (Phase 3)

- **Test Suite**: `pytest -q` re-executed independently $\rightarrow$ **5/5 passed in 5.01s**.
- **Numerical Correctness**: `Adaptive_Mixed_INT4_INT8` (`0.001397` MSE) strictly beat `Uniform_INT4_Sim` (`0.001651` MSE) by **15.4%**.
- **Negative / Honest Findings**:
  - `Uniform_INT4_Sim` (`21.457 ms`) was **slower** than `Baseline_FP32` (`21.016 ms`) because simulated INT4 dequantizes to FP32 without packed SIMD/LUT kernels.
  - `Energy (J/token)` is **UNAVAILABLE** on this Windows CPU host.
