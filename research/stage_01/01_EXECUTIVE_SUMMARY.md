# 01 — Executive Summary: EDGE-LLM-X Stage 01

## 1. Mission & Scope
**EDGE-LLM-X (Stage 01)** is an evidence-driven scientific investigation into executing Large Language Models (LLMs) on resource-constrained edge hardware—explicitly spanning **Laptops (8–32 GB)**, **Mobile (Android)**, **Watches (wearables)**, **Boards (NVIDIA Jetson)**, **Uno-class microcontrollers (TinyML/task-specific)**, **Raspberry Pi (4/5)**, and **Meta-class smart glasses / AR-VR wearables**—while balancing accuracy, reasoning preservation, inference speed, memory efficiency, energy efficiency, and reliability.

> [!IMPORTANT]
> **Core Principle**: All six objectives cannot be maximized simultaneously. Edge LLM deployment is governed by hard physical ceilings—primarily **DRAM/LPDDR memory bandwidth** during autoregressive decode, **SRAM/DRAM capacity**, and **passive thermal dissipation (TDP)**—and by **reasoning sensitivity** under extreme (<4-bit) compression.

## 2. Key Scientific Findings (Evidence-Backed)
1. **Decode is Memory-Bandwidth Bound; Prefill is Compute-Bound (Roofline Law)**:
   - Autoregressive token generation (batch=1) has an operational intensity of ~1–2 FLOPs/byte, saturating memory bandwidth (e.g., 50–100 GB/s on LPDDR5X, 200–400 GB/s on Apple Silicon, vs. 1,000+ GB/s on discrete GPUs) long before saturating compute (`arXiv:2402.16363`).
   - **Implication**: Reducing *bits-per-weight* directly accelerates decode **only if** dequantization/lookup overhead does not exceed memory-transfer savings.
2. **The 4-Bit Sweet Spot vs. Sub-4-Bit Reality**:
   - **4-bit weight quantization (W4A16 / GGUF Q4_K_M / AWQ / GPTQ)** preserves >98–99% of FP16 perplexity and general zero-shot accuracy on 7B+ models while cutting memory by ~3.5–4x.
   - **Sub-4-bit (1.58-bit to 3-bit) PTQ** (e.g., BiLLM, AQLM, QuIP#) achieves impressive *storage* compression, but **does not yield automatic end-to-end hardware speedups** on standard GPUs/NPUs without specialized bit-serial/LUT kernels such as **T-MAC** (`arXiv:2407.00088`), **bitnet.cpp** (`arXiv:2502.11880`), or **BitBLAS** (OSDI '24).
   - **Native 1.58-bit Ternary (BitNet b1.58)** (`arXiv:2402.17764`) trained from scratch matches FP16 quality at 3B+ scale and achieves 2.37x–6.17x CPU speedups via `bitnet.cpp`.
3. **Reasoning Degrades Faster Than Perplexity**:
   - Multi-step mathematical reasoning (GSM8K, MATH, AIME) and non-English human-evaluated reasoning (`arXiv:2407.03211`) degrade sharply under aggressive (<4-bit) quantization or uniform layer pruning, even when WikiText-2 perplexity looks benign (`arXiv:2501.03035`).
   - **Mitigation**: Reasoning-aware mixed precision, step-aligned LoRA restoration (`arXiv:2501.03035`), progressive KV-cache mixed precision (`PM-KVQ`, `arXiv:2505.21206`), and tool-offloading (`PAL`, `ToRA`) preserve reasoning far better than uniform compression.
4. **Storage Compression $\neq$ Inference Acceleration**:
   - Unstructured pruning (Wanda, SparseGPT at 50%) compresses storage but yields **zero speedup** on dense GPUs without 2:4 Sparse Tensor Cores (`arXiv:2104.08378`) or sparse CPU engines (DeepSparse).
   - Structured pruning (`LLM-Pruner`, `SliceGPT`, `ShortGPT`, `Gromov et al.`) reduces dense matrix dimensions and KV-cache depth, delivering **real wall-clock speedups** on any hardware.
5. **Hardware Target Reality Check**:
   - **Uno / Microcontrollers (<1 MB–2 MB SRAM)**: Cannot run conventional billion-parameter LLMs; strictly restricted to TinyML / task-specific <10M–50M models.
   - **Watch / Meta-class Smart Glasses (512 MB–4 GB RAM, 1–5 W TDP)**: Restricted to 100M–1.5B heavily quantized models or hybrid edge-cloud/companion-phone offloading (`arXiv:2509.07260`, `arXiv:2503.16475`).
   - **Mobile (Android 8–16 GB) & Raspberry Pi 5 (4–8 GB)**: Viable for 1B–3B (RPi5) and 3B–8B (flagship Android) at 4-bit; sustained mobile inference suffers **10–50% thermal throttling** (`arXiv:2603.23640`).
   - **Laptops & Jetson Orin (16–64 GB)**: Viable for 7B–32B (4-bit) and MoE/hybrid execution (`PowerInfer`, `KTransformers`, `MLX`).

## 3. Literature Coverage
- **200+ primary papers** collected, deduplicated, and cataloged in [11_RESEARCH_PAPER_DATABASE.csv](file:///d:/current%20project/quant/research/stage_01/11_RESEARCH_PAPER_DATABASE.csv) and [16_REFERENCES.bib](file:///d:/current%20project/quant/research/stage_01/16_REFERENCES.bib).
- Full decision recommendations for Stage 02 are detailed in [17_STAGE_01_FINAL_REPORT.md](file:///d:/current%20project/quant/research/stage_01/17_STAGE_01_FINAL_REPORT.md).
