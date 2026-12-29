# 14 — Next-Stage (Stage 05) Implementation Plan

1. **Install `llama-cpp-python` + `transformers`** (CPU wheels, <500 MB) and download **1 compact 1.5B–1.7B model** (`Qwen2.5-1.5B-Instruct` GGUF `Q4_K_M` / `Q8_0`, ~1.0–1.8 GB).
2. **Evaluate Real Baselines**: Measure GSM8K (100-sample subset), WikiText-2 PPL, peak RAM, and sustained tok/s.
3. **Test Hypothesis (`13_SELECTED_RESEARCH_HYPOTHESIS.md`)**: Run sensitivity-guided mixed precision + Step-Aligned LoRA / `PAL` and verify against rejection criteria.
