# 15 — Glossary and Learning Guide

- **Autoregressive Decode**: Generating one token at a time; memory-bandwidth bound on edge devices.
- **Prefill**: Processing the input prompt in parallel; compute-bound.
- **Roofline Model**: Visualizes whether performance is limited by memory bandwidth ($\text{OI} \times \text{BW}$) or peak compute ($\text{FLOP/s}$).
- **Operational Intensity (OI)**: FLOPs executed per byte of memory transferred.
- **PTQ vs. QAT**: Post-Training Quantization (no retraining) vs. Quantization-Aware Training (simulates quantization during training).
- **GQA / MLA**: Grouped-Query Attention / Multi-head Latent Attention — architectural ways to shrink KV-cache memory.
- **Speculative Decoding**: Using a small fast draft model/head (`EAGLE-2`, `LayerSkip`) to propose tokens verified in parallel by the target model, giving lossless speedups.
- **LUT-GEMM / T-MAC**: Table-lookup matrix multiplication that avoids floating-point multiply-accumulate for 1–4 bit weights.
- **N:M Sparsity (2:4)**: Keeping at most 2 non-zero weights per 4-element block, enabling 2x hardware speedup on NVIDIA Ampere+ Sparse Tensor Cores.
