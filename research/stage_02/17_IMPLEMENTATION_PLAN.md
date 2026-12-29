# 17 — Stage 03 Implementation Plan (Roadmap)

1. **Phase 1 — Hardware & Model Profilers**: Implement `HardwareProfiler` ($\mathbf{h}$) and `ModelSensitivityProfiler` ($\Omega_g$) in Python.
2. **Phase 2 — Precision & KV Engine**: Integrate `llama.cpp` (`Q4_K_M`), `AWQ`/`Marlin`, `PM-KVQ`/`KIVI`, and Step-Aligned LoRA restoration.
3. **Phase 3 — Adaptive Execution & Kernels**: Wire `LayerSkip`/`EAGLE-2`, `TokenSkip`, and `T-MAC`/`bitnet.cpp` backends with automatic fallback.
4. **Phase 4 — Validation Suite**: Execute `16_EXPERIMENT_DESIGN.md` across Laptop, RPi 5, Mobile, and Jetson; log Pareto frontiers.
