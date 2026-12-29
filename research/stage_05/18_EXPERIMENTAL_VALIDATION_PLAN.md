# 18 — Experimental Validation Plan

- **Metrics**: Accuracy (MMLU, GSM8K, HumanEval+), Sustained tok/s (10-turn), Peak RAM/VRAM, Energy (J/token where measurable), Thermal stability.
- **Baselines**: FP16/BF16, `Dynamic_INT8`, `GGUF Q4_K_M`, `AWQ`.
- **Rule**: Construct Pareto frontiers; never claim universal superiority.
