# 03 — Selected Architecture: EDGE-LLM-X (Candidate B Revised)

## 1. Selection Rationale
**Candidate B (Aggressive Compression with Reasoning Preservation)** is selected because it:
1. Works with **existing open-weight models** (Qwen2.5/3, Llama-3.1/3.2, Gemma-3, Phi-4, DeepSeek-R1-Distill) without requiring multi-million-dollar pretraining from scratch (unlike Candidate C).
2. Directly solves Candidate A's two fatal edge bottlenecks: **KV-cache OOM** (via `KIVI`/`PM-KVQ`) and **reasoning collapse** (via Step-Aligned LoRA Restoration + `TokenSkip`).
3. Includes **explicit runtime fallback** to `Q4_K_M` / `AWQ` when a target NPU/GPU lacks arbitrary mixed-precision kernels.

## 2. End-to-End System Architecture
```mermaid
flowchart TD
    HW["Hardware Intelligence Engine (h)"] --> OPT["Multi-Objective Pareto Optimizer"]
    MOD["Model Intelligence Engine (S)"] --> OPT
    OPT --> PREC["Adaptive Mixed-Precision (W4/W8 + Fallback)"]
    PREC --> REAS["Reasoning Preservation (Step-LoRA + PM-KVQ + TokenSkip)"]
    REAS --> EXEC["Adaptive Execution (LayerSkip / EAGLE-2)"]
    EXEC --> KERN["Kernel Engine (Marlin / MLX / T-MAC / llama.cpp)"]
```

## 3. Deployment Modes (Explicitly Separated)
- **Mode 1 — Resident Single-Device**: Entire quantized model + 2-bit KV cache fits in RAM/VRAM (Laptop, Flagship Mobile, Jetson, RPi 5).
- **Mode 2 — Storage-Backed**: `mmap` / `LLM in a flash` / `PowerInfer-2` UFS streaming when model > DRAM.
- **Mode 3 — Distributed Edge**: `Prima.cpp` / `LinguaLinked` across trusted local devices.
