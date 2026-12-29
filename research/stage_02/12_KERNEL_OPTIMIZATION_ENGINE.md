# 12 — Hardware-Aware Kernel Engine

## 1. Kernel Selection Matrix (Verified Kernels First)
| Hardware Backend | Primary Verified Kernel | Target Precision | Key Optimization |
| :--- | :--- | :--- | :--- |
| **x86 (`AVX2`, `AVX-512`, `AMX`)** | `llama.cpp` / `bitnet.cpp` / `T-MAC` | `Q4_K_M`, `W1.58A8` | SIMD shuffle LUTs, AMX tile GEMM |
| **ARM (`NEON`, `SVE2`, `SME`)** | `llama.cpp` / `T-MAC` / `ExecuTorch XNNPACK` | `Q4_K_M`, `W1.58A8` | 128-bit NEON LUTs, SME matrix-vector split |
| **NVIDIA (`CUDA`)** | `Marlin` / `BitBLAS` / `FlashAttention-2` | `W4A16`, `W2A16` | Register-level dequant + Tensor Core MMA |
| **Apple Silicon (`Metal` / `MLX`)** | `MLX` / `llama.cpp Metal` | `Q4_K_M` / `4-bit` | Unified memory zero-copy + prefix cache |
| **Cross-Vendor (`Vulkan` / `ROCm`)** | `llama.cpp Vulkan` / `vLLM ROCm AITER` | `Q4_K_M`, `FP8` | Command-buffer fusion to cut dispatch latency |
| **Mobile NPU (`Hexagon`, `ANE`)** | `ExecuTorch QNN` / `CoreML` | `W4A8`, `W8A8` | HMX/HVX prefill acceleration |
