# 09 — Hardware Co-Design & Edge Target Analysis (Domain F)

## 1. Simple English Explanation
Hardware is the ultimate referee. A desktop GPU has 1,000+ GB/s of memory bandwidth and active fans; a smartphone has ~50–77 GB/s and no fan (so it throttles when hot); a smartwatch or smart glasses have tiny batteries and 1–4 GB of RAM; and an Arduino Uno has kilobytes of RAM. **Hardware co-design** matches the model size, bit-width, and kernel to the physical limits of each chip.

## 2. Roofline Model & Physical Limits
$$\text{Attainable Performance (FLOP/s)} = \min\Big(\text{Peak Compute}, \; \text{Operational Intensity} \times \text{Memory Bandwidth}\Big)$$
- **Prefill**: High operational intensity (compute-bound) $\rightarrow$ **Mobile NPUs** (Qualcomm Hexagon, Apple ANE, MediaTek APU) and **GPU Tensor Cores** excel here.
- **Decode (Batch=1)**: Low operational intensity (~1–2 FLOPs/byte, memory-bandwidth-bound) $\rightarrow$ **LPDDR5X / Unified Memory bandwidth** dictates tokens/sec.

## 3. Target-by-Target Hardware Analysis
1. **Laptop (8–32 GB, x86 AVX2/AVX-512/AMX, Apple Silicon Metal/MLX, Vulkan/CUDA)**:
   - *Apple Silicon Unified Memory*: `MLX` achieves highest sustained throughput (`arXiv:2511.05502`).
   - *x86/ARM CPUs*: `T-MAC` (`arXiv:2407.00088`) and `bitnet.cpp` (`arXiv:2502.11880`) deliver 2.37x–6.17x speedups via LUT kernels.
2. **Mobile (Android Flagship, 8–16 GB LPDDR5X, Hexagon NPU / MediaTek APU)**:
   - *Thermal Throttling*: Sustained load causes **10%–50% throughput loss** (`arXiv:2603.23640`).
   - *Storage-Backed*: `PowerInfer-2` (`arXiv:2406.06282`) pipelines UFS 4.0 + Hexagon NPU + CPU.
3. **Board (NVIDIA Jetson Orin AGX/NX, 16–64 GB Unified)**:
   - `AWQ TinyChat` achieves 3.2x–3.3x speedup; DVFS power-mode tuning beats default `MAXN` for J/token (`arXiv:2506.09554`).
4. **Raspberry Pi 4 / 5 (4–8 GB, ARM NEON)**:
   - Practical interactive ceiling is **1B–3B** (`Q4_K_M` or `BitNet-b1.58-3B` at ~11 tok/s via `T-MAC`); `Llamafile` beats `Ollama` by up to 4x (`arXiv:2511.07425`).
5. **Watch (Smartwatches, 0.5–2 GB RAM, 1–3 W TDP)**:
   - Restricted to **100M–500M** quantized SLMs (`HealthSLM-Bench` `arXiv:2509.07260`, `SensorLM` `arXiv:2506.09108`) or companion-phone offloading.
6. **Meta-Class (Smart Glasses / AR-VR, 2–8 GB RAM, 2–7 W TDP)**:
   - On-device perception + lightweight SLM, often paired with companion phone/cloud for heavy reasoning (`LLM-Glasses` `arXiv:2503.16475`).
7. **Uno / Microcontrollers (<2 MB SRAM)**:
   - **Not viable for billion-parameter LLMs**; strictly TinyML / task-specific <10M models (`TFLite Micro`).
