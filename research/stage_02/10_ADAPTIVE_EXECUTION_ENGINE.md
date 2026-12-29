# 10 — Adaptive Execution Engine

## 1. Mechanisms
- **Self-Speculative Decoding (`LayerSkip`)** (`arXiv:2404.16710`): Early layers draft tokens, remaining layers verify in parallel—**zero extra draft-model memory**, up to 1.8x–2.1x speedup.
- **Feature-Level Speculative (`EAGLE-2`)** (`arXiv:2406.16858`): Used when 0.2B–0.9B draft head fits in RAM/VRAM, delivering **3.05x–4.26x lossless speedup**.
- **Dynamic Early Exit (`DEER`)** (`arXiv:2504.15895`): Monitors confidence at reasoning transition tokens (`Wait`) to stop overthinking.
- **CPU/GPU/NPU Hybrid**: NPU/GPU handles compute-bound prefill; CPU/GPU handles memory-bound decode (`PowerInfer-2`).

## 2. Routing Overhead Guardrail
Dynamic execution is **not** assumed faster than static execution: if draft acceptance rate $\alpha < 0.5$ or tree-verification overhead exceeds memory-bandwidth savings, the engine automatically disables speculation and reverts to static decode.
