# 13 — Selected Research Hypothesis (Stage 05)

- **Hypothesis**: On a 1B–1.7B open-weight LLM (`Qwen2.5-1.5B-Instruct` or `SmolLM2-1.7B`) running on a 16 GB CPU-only laptop, **Sensitivity-Guided Mixed Precision (4-bit bulk + 8-bit top-25% reasoning-sensitive layers) + Step-Aligned LoRA Restoration** will retain $\ge 95\%$ of FP16/INT8 GSM8K accuracy while reducing model memory by $\ge 3.5\times$ vs. FP16.
- **Baseline**: Uniform 4-bit (`Q4_K_M` / `AWQ`) and `Dynamic_INT8`.
- **Independent Variable**: Mixed-precision allocation + 300-trace Step-Aligned LoRA.
- **Dependent Variables**: GSM8K accuracy, WikiText-2 PPL, peak RAM (GB), sustained P50/P95 tok/s.
- **Rejection Criteria**: Reject if GSM8K gain over uniform 4-bit is $< 1.5\%$ OR if sustained tok/s drops by $> 15\%$.
