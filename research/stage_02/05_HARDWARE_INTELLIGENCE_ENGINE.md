# 05 — Hardware Intelligence Engine

## 1. Purpose & Evidence
Fixed quantization configs fail across heterogeneous edge devices (`arXiv:2402.16363`, `arXiv:2603.23640`). The Hardware Intelligence Engine probes the host at startup/compile-time to construct a **Hardware Capability Vector** $\mathbf{h}$ and **Resource Budget Model**.

## 2. Discovered Hardware Capability Vector ($\mathbf{h}$)
| Dimension | Probed Attributes |
| :--- | :--- |
| **CPU & ISA** | x86 (`AVX2`, `AVX-512`, `Intel AMX`) vs. ARM (`NEON`, `SVE2`, `SME`), physical/logical cores, L1/L2/L3 cache sizes |
| **Memory** | Available RAM, Unified vs. Discrete VRAM, DDR4/DDR5/LPDDR5X bandwidth (GB/s) |
| **Accelerators** | GPU (`CUDA`, `ROCm`, `Vulkan`, `Metal`), Mobile NPU (`Qualcomm Hexagon`, `Apple ANE`, `MediaTek APU`) |
| **Storage & I/O** | NVMe / UFS 4.0 sequential & random read throughput (MB/s) |
| **Thermal & Power** | TDP (W), passive vs. active cooling, DVFS thermal throttling threshold |
| **Kernel Support** | Available verified kernels (`Marlin`, `llama.cpp`, `MLX`, `T-MAC`, `bitnet.cpp`, `ExecuTorch QNN`) |

## 3. Decision Rules
- If $\text{ISA} \supseteq \{\text{AVX2/NEON}\}$ and model is ternary $\rightarrow$ route to `bitnet.cpp` / `T-MAC`.
- If Apple Silicon Unified Memory $\rightarrow$ route to `MLX` (`arXiv:2511.05502`).
- If NVIDIA Ampere+ GPU $\rightarrow$ route to `Marlin` W4A16 + `KIVI` 2-bit KV.
- If Mobile SoC with Hexagon NPU $\rightarrow$ NPU prefill + CPU/GPU decode (`arXiv:2406.06282`), with sustained thermal cap.
