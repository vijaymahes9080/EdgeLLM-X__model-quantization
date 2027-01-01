# Research Analyst Log: Running a 32B LLM in ≤ 2 GB RAM (Zero Parameter Loss)

**Role:** Research Analyst  
**Target:** Run a 32B-parameter LLM inside a strict **2 GB (2,048 MB) RAM** budget without losing parameters, maximizing accuracy and tokens/sec.  
**Host Baseline:** Windows 11, 16-core AMD64 CPU, 16.47 GB RAM (9.23 GB free), CPU-only (`cuda_available: false`).

---

## Iteration 1: Literature & SOTA Mechanism Synthesis

### 1. Weight Streaming & Sparsity (No Parameter Loss)
- **LLM in a Flash (Apple):** Keeps full weights on NAND flash/SSD (`mmap`) and streams only active neurons on-demand, using **windowing** (reusing recently activated neurons) and **row-column bundling** to maximize SSD read bandwidth.
- **PowerInfer-2:** Decomposes matrix multiplications into fine-grained **polymorphic neuron clusters**, predicting active neurons dynamically and caching hot neurons in RAM while streaming cold neurons from storage.
- **AirLLM:** Layer-by-layer sequential streaming using meta-device initialization so only 1 layer resides in memory at a time.

### 2. Ultra-Low-Bit KV Cache & State Compression
- **KIVI (2-bit):** Tuning-free asymmetric 2-bit KV cache quantization — **per-channel** for Keys (handles channel outliers) and **per-token** for Values, plus a small FP16 sliding-window buffer.
- **KVQuant:** Outlier-aware calibration and per-vector scaling for multi-million-token contexts.
- **Coupled Quantization (CQ, 1-bit):** Exploits inter-channel joint entropy to compress KV cache down to **1 bit** per parameter.
- **DASC / LeapQuant (GDN / Linear Attention):** Decay-aware state compression protecting slow-decay recurrent channels in Gated DeltaNet (GDN) hybrid architectures.

---

## Iteration 2: Local `EDGE-LLM-X` Baseline Verification

Executed `python scripts/run_5_experiments_harness.py` → wrote 15 rows to `research/studio/EXPERIMENT_TRACKER.csv`.

Key verified winners on this CPU host:
- **EXP-1 (`pal_1shot_self_repair`):** `accuracy = 1.0000`, `latency_ms = 0.154`, `rss_mb = 196.47`
- **EXP-2 (`APEX2G_UNIFIED_GDN_3_1`):** `eff_bits = 0.88`, `compression_ratio = 18.29x`, `mse = 0.080499`, `cpu_latency_ms = 4.327`
- **EXP-3 (`sqlite_fts5_bm25_plus_semantic_rrf`):** `recall_at_3 = 1.0000`, `p50_ms = 1.337`
- **EXP-6 (`FLASH_SPARSE_32B_90PCT`):** `effective_tok_s = 12.06`, `peak_rss_mb = 263.41`, `bytes_read_mb = 17.59`, `sparsity = 0.90`

---

## Next Steps (Iteration 3 Queue)
1. **Windowing + Neuron Caching:** Combine `FLASH_SPARSE_32B_90PCT` with hot-neuron caching (PowerInfer-2 style) to reduce `bytes_read_mb` below `17.59 MB/token`.
2. **Real GGUF 32B Stress Test:** Benchmark a real quantized 32B GGUF (`Q4_K_M` or `IQ2_XS`) with `mmap` streaming under a 2 GB RAM cap.
3. **Combined Budget Check:** Verify `Model RSS + APEX-2G KV Cache + Hybrid RAG` stays strictly `< 2,048 MB` under long-context (8K–32K) generation.
