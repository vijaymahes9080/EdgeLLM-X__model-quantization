# 08 — Reasoning Preservation Engine

## 1. Intrinsic vs. System-Level Separation
- **Intrinsic Reasoning**: Restoring/preserving the model's internal multi-step logic under compression.
- **System-Level Reasoning**: External Python execution (`PAL`/`ToRA`), local RAG (`Search-R1`), or cloud escalation (`Cascade Routing`/`Tandem`).

## 2. Core Mechanisms
1. **Step-Aligned LoRA Restoration** (`arXiv:2501.03035`): Compares FP16 vs. 4-bit traces on 300–500 reasoning problems, locates earliest divergence, and fine-tunes lightweight LoRA adapters (3–5 min on 1 GPU) to restore math/code margins.
2. **PM-KVQ & MixKVQ** (`arXiv:2505.21206`, `arXiv:2512.19206`): Protects critical Key-cache channels and early reasoning blocks at higher precision during long-CoT.
3. **TokenSkip / Step-Entropy CoT Compression** (`arXiv:2502.12067`, `arXiv:2508.03346`): Cuts redundant CoT tokens by **40%–80%** with <0.4% GSM8K drop, directly reducing edge decode latency and KV-cache pressure.
4. **Tool-Assisted Fallback (`PAL`)**: Offloads brittle multi-digit arithmetic to a local sandboxed Python interpreter.
