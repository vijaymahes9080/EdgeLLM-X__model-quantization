# 11 — Failure and Risk Register

1. **Simulated INT4 Speedup Illusion**: Simulated INT4 does not accelerate CPU inference; must integrate `llama-cpp-python` (`Q4_K_M`) or `T-MAC` in Stage 05.
2. **Unhealed SVD Accuracy Loss**: 50% SVD without recovery training causes `0.07541` MSE; **recommend removing unhealed SVD** from the default pipeline.
3. **Synthetic-Only Validation**: Stage 03 validated on a 4-layer synthetic Transformer; Stage 05 must validate on a real 1B–1.5B open-weight LLM (e.g., `Qwen2.5-1.5B-Instruct` or `SmolLM2-1.7B`).
