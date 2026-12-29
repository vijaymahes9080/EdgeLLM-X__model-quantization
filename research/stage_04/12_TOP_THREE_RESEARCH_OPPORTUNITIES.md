# 12 — Top Three Research Opportunities

1. **Rank 1 (Selected): Reasoning-Aware Mixed Precision + Step-Aligned LoRA Restoration** — Combines sensitivity-guided `Q4_K_M`/INT4+INT8 allocation with 300-trace step-aligned LoRA recovery (`arXiv:2501.03035`) on 1B–3B edge models.
2. **Rank 2: Adaptive 2-bit KV Cache (`PM-KVQ` + `KIVI`) for Long-CoT** — Protects early/sensitive reasoning blocks at 4-bit while compressing bulk KV to 2-bit.
3. **Rank 3: `TokenSkip` + `PAL` Hybrid Reasoning** — Cuts CoT tokens by 40% while offloading arithmetic to local Python.
