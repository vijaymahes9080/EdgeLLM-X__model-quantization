# 13 — Research Gaps: EDGE-LLM-X Stage 01

1. **Sub-4-Bit Reasoning Preservation Without Retraining**: Most 2-bit/3-bit PTQ methods (`AQLM`, `QuIP#`) optimize perplexity, yet multi-step math/code reasoning collapses (`arXiv:2501.03035`). Training-free reasoning-aware mixed precision remains underexplored.
2. **Standardized Thermal-Equilibrium & J/Token Benchmarks**: Most mobile/wearable papers report burst (1-run) tokens/sec, hiding the **10%–50% sustained thermal throttling** (`arXiv:2603.23640`).
3. **Sub-4-Bit NPU Kernel Ecosystem**: While CPUs have `T-MAC` and `bitnet.cpp` and NVIDIA GPUs have `Marlin` and `BitBLAS`, mobile NPUs (Qualcomm Hexagon, MediaTek APU, Apple ANE) lack open, standardized 1.58-bit/2-bit kernels.
4. **Wearable & Meta-Class Smart-Glasses SLMs**: Very few standardized benchmarks exist for 100M–1B models under 1–5 W TDP (`HealthSLM-Bench`, `LLM-Glasses` are early exceptions).
5. **Multilingual Human-Evaluated Compression**: Automated benchmarks mask up to **16% human-evaluated degradation** in non-English reasoning (`arXiv:2407.03211`).
