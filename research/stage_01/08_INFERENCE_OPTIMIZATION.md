# 08 — Inference Engine & Optimization Research (Domain E)

## 1. Simple English Explanation
Even a perfectly quantized model will run slowly if the inference engine wastes time moving data between disk, RAM, and processor caches, or if it generates only one token per full model pass. Modern inference engines (**llama.cpp**, **vLLM**, **MLX**, **BitBLAS**) use **speculative decoding** (guessing multiple tokens at once), **KV-cache paging/quantization**, and **fused kernels** to squeeze maximum speed out of limited edge memory bandwidth.

## 2. Technical & Mathematical Foundation
- **Speculative Decoding** (`arXiv:2211.17192`): Draft model $q(x)$ proposes $K$ tokens; target model $p(x)$ verifies all $K$ in parallel. Modified rejection sampling accepts with $\min(1, p(x)/q(x))$, guaranteeing **exact mathematical equivalence** to $p(x)$.
- **EAGLE-2** (`arXiv:2406.16858`): Uses a lightweight feature-level draft head + dynamic confidence-reranked draft trees for **3.05x–4.26x lossless speedup**.
- **LayerSkip** (`arXiv:2404.16710`): Self-speculative decoding using early layers as the draft model—**zero extra draft-model memory**.
- **KIVI** (`arXiv:2402.02750`): Tuning-free 2-bit KV cache (per-channel Keys, per-token Values), achieving **2.35x–3.47x throughput** and 4x larger batches.
- **Marlin** (`arXiv:2408.11743`): Register-level INT4-to-FP16 dequantization fused with Tensor Core MMA, achieving near-ideal **~4x speedup** up to batch 16–32.

## 3. Edge Inference Engine Stack Diagram
```mermaid
flowchart TD
    Req["User Prompt"] --> Prefill["Prefill Phase (Compute-Bound): FlashAttention-2 / NPU"]
    Prefill --> KV["KV Cache: PagedAttention + KIVI (2-bit) / SnapKV"]
    KV --> Decode["Decode Phase (Memory-Bandwidth-Bound)"]
    Decode --> Spec["Speculative: EAGLE-2 / LayerSkip (2x-4x)"]
    Decode --> Kernels["Fused Kernels: Marlin (GPU) / T-MAC (CPU) / bitnet.cpp"]
    Decode --> Offload["Oversized Models: mmap / LLM in a flash / PowerInfer"]
```

## 4. Throughput vs. Latency vs. Memory Traffic
- **Single-user Edge (Batch=1)**: Latency (TPOT) is governed by **memory traffic** ($\text{Model Bytes} / \text{Bandwidth}$). Speculative decoding (`EAGLE-2`, `LayerSkip`) and 4-bit/1.58-bit kernels (`Marlin`, `T-MAC`, `bitnet.cpp`) directly cut latency.
- **Multi-user Edge Server**: Throughput is governed by **continuous batching** (`Orca`) + **PagedAttention** (`vLLM`) + **chunked prefill** (`Sarathi`).
- **Storage-Backed Offloading** (`AirLLM`, `LLM in a flash`): Enables 7B–70B models on 4–8 GB RAM, but PCIe/flash I/O makes `AirLLM` too slow for interactive chat; `PowerInfer-2` (UFS 4.0 + NPU/CPU pipelining) achieves 11.68 tok/s on 47B MoE.
