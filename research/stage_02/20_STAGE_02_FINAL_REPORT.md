# 20 — Stage 02 Final Report & Independent Architecture Review

## 1. Independent Architecture Review (Challenge & Revisions)
1. **Unproven Assumption Flagged**: Arbitrary per-tensor mixed precision (e.g., mixing INT3/INT5/INT6) is **not** supported by most mobile NPUs or `Marlin`.
   - *Revision*: Constrained precision search to **runtime-verified bit-widths** $\mathcal{B}(\mathcal{K}_{\text{isa}})$ with automatic `GGUF Q4_K_M` fallback.
2. **Hidden Memory Overhead Flagged**: `EAGLE-2` draft heads add 0.2B–0.9B parameters, which can OOM 4–8 GB devices.
   - *Revision*: Default to **`LayerSkip` (zero extra memory)** on $\le 8\text{ GB}$ devices, reserving `EAGLE-2` for $\ge 16\text{ GB}$ targets.
3. **Dynamic Execution Overhead Flagged**: Speculative decoding can be slower than static decode when acceptance rate $\alpha < 0.5$ on out-of-distribution code/math.
   - *Revision*: Added an **acceptance-rate guardrail** that disables speculation dynamically if $\alpha < 0.5$.
4. **Benchmark Bias Flagged**: Burst mobile benchmarks hide thermal throttling.
   - *Revision*: Mandated **10-turn sustained-load telemetry** and **J/token** in `16_EXPERIMENT_DESIGN.md`.

## 2. Final Verdict & Stage 03 Approval Gate
**Selected Architecture**: **Candidate B (Revised)** — Sensitivity-Guided 4-bit/Mixed-Precision + `PM-KVQ`/`KIVI` 2-bit KV + Step-Aligned LoRA Restoration + `TokenSkip` + `LayerSkip`/`EAGLE-2` + Verified Kernel Routing.

> [!IMPORTANT]
> **Do not begin Stage 03 implementation** until this Stage 02 report is reviewed and approved.
