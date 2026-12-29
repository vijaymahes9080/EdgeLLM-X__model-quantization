# 17 — Stage 01 Final Report & Stage 02 Decision Gate

## 1. Critical Scientific Investigation (Key Questions Answered)
1. **Minimum memory per model class (4-bit + KV headroom)**:
   - 100M–500M: ~0.1–0.4 GB (Watch / Meta-class / RPi)
   - 1B–3B: ~0.8–2.5 GB (RPi 5 / Mobile / Laptop)
   - 7B–8B: ~4.5–6.0 GB (Flagship Mobile / 8–16 GB Laptop / Jetson)
   - 13B–14B: ~8.5–10.5 GB (16 GB+ Laptop / Jetson Orin)
   - 30B–32B: ~18–22 GB (32 GB+ Workstation / Jetson AGX Orin 64 GB)
   - 65B–70B: ~38–45 GB (Workstation / Hybrid `PowerInfer` / `KTransformers`)
2. **Most sensitive tensors**: Attention output projections, first/last Transformer layers, outlier activation channels, and Key cache channels during long-CoT (`PM-KVQ`, `MixKVQ`).
3. **Mixed precision for sensitive layers**: Yes—retaining sensitive layers/channels in FP16/INT8 while quantizing bulk layers to 4-bit/2-bit (`AWQ`, `SpQR`, `PM-KVQ`) preserves reasoning far better than uniform compression.
4. **Methods genuinely reducing memory bandwidth**: W4A16/W4A4 (`AWQ`, `Marlin`, `QuaRot`), `bitnet.cpp` (1.58-bit), `T-MAC` (LUT), `GQA`/`MLA`, `KIVI` (2-bit KV), and structured pruning (`LLM-Pruner`, `ShortGPT`).
5. **When offloading becomes slower than local**: Per-token PCIe/SSD streaming (`AirLLM`) is orders of magnitude slower than in-DRAM inference; offloading only stays interactive when exploiting activation sparsity + pipelining (`PowerInfer-2`, `LLM in a flash`).
6. **Preserving mathematical reasoning**: 4-bit (`Q4_K_M`/`AWQ`) + step-aligned LoRA restoration (`arXiv:2501.03035`) + `PM-KVQ` + tool offloading (`PAL`/`ToRA`).
7. **Sparse execution on consumer hardware**: Unstructured sparsity gives **no speedup** on dense GPUs; only **2:4 N:M** (on Ampere+ GPUs) or **CPU sparse engines** (`DeepSparse`) yield real speedups.
8. **Adaptive vs. static computation**: Dynamic early-exit (`LayerSkip`, `DEER`) and `EAGLE-2` speculative decoding consistently outperform static execution on latency without losing accuracy.
9. **Complementary vs. conflicting stacks**:
   - *Complementary*: `GQA` + `AWQ/SpinQuant (4-bit)` + `KIVI (2-bit KV)` + `EAGLE-2 / LayerSkip` + `Marlin/T-MAC`.
   - *Conflicting*: Unstructured sparsity + Mobile NPU; 2-bit codebook PTQ (`AQLM`) + real-time CPU/NPU without LUT kernels.

## 2. Ranked Research Hypotheses for Stage 02
1. **Rank 1 (Highest Feasibility & Impact)**: *4-bit Quantization (`Q4_K_M` / `AWQ`) + `KIVI` 2-bit KV + `LayerSkip`/`EAGLE-2` + Step-Aligned LoRA Restoration* on 1B–8B models across Laptop, Mobile, Jetson, and RPi 5.
2. **Rank 2 (High Impact for CPU/Edge)**: *Native 1.58-bit (`BitNet b1.58`) + `bitnet.cpp` / `T-MAC` LUT kernels* for Raspberry Pi 5, Laptop CPU, and Watch/Meta-class SLMs.
3. **Rank 3 (High Impact for Reasoning)**: *`TokenSkip` / Step-Entropy CoT Compression + `PAL` local Python tool-offloading* to cut edge latency by 40%+ while protecting math/code accuracy.

## 3. Stage 02 Decision Recommendation
Proceed to **Stage 02 (Controlled Benchmarking & Prototyping)** only after user approval of this report, focusing first on **Rank 1** and **Rank 2** stacks with standardized **sustained-load tokens/sec, peak RAM, J/token, and GSM8K/HumanEval+ accuracy** telemetry.
