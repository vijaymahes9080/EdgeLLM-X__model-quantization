# EDGE-LLM-X — Master 71-Source Research-to-Production Archive (`Path B v2` / `APEX-2G`)

> Synthesized from 71 primary sources across Architecture, Extreme Quantization, Pruning/Distillation, Reasoning Preservation, KV-Cache/Memory, Edge Hardware/Retrieval, and Evidence-Gating Tradecraft.

## 1. Core Architectural Synthesis
- **Physical Reality (2,048 MB RAM Ceiling)**: Dense 32B models require `6.32 GB` even at 1.58-bit; full-attention 32K FP16 KV caches require `3,584 MB`.
- **Phase 1 (Deployable Today — Path B v2)**: `0.5B–0.6B` Instruct SLM (`Q4_K_M`, ~0.39–0.48 GB) or `BitNet b1.58 2B4T` (`bitnet.cpp` / `T-MAC`) + Asymmetric `K4V2` / `PM-KVQ` KV cache + `FlashFTS5KnowledgeStore` (SQLite FTS5 BM25 + 1-bit `sqlite-vec` RRF) + `PAL` sandboxed Python.
- **Phase 3 (Clean-Sheet `APEX-2G` Target)**: `0.9B` unique `W1.58A8` core (`215 MB` DRAM) with **3:1 Gated DeltaNet + Unified `K=V` Attention** (`26.2 MB` KV @ 32K ctx), **2P/6R/2C Recurrent-Depth** (`r=2–16` adaptive loops), **32K–64K BBPE + PLE**, and **4 KiB-aligned Flash PKM**.

## 2. Key Contradictions & Myth-Busting
1. **`K2V4` vs. `K4V2`**: At equal KV bit budgets, `K2V4` collapses to `54.7%` on GSM8K while `K4V2` retains `75.2%` (`KV-AdaQuant`).
2. **Headline NPU TOPS vs. Reality**: Decode is DRAM-bandwidth bound (`6.2 GB/s` on 2 GB Cortex-A55); naive Snapdragon 8 Gen 3 NPU offloading slows prefill `1.27–1.62x` and increases battery drain `22–51%`.
3. **Storage vs. Speed**: `Q4_K_M` group size `32` vs. `128` can thrash GPU cache; unstructured sparsity yields zero CPU speedup; `r=8` recurrent loops without L2/L3 residency drop decode from `~28.8 tok/s` to `~3.6 tok/s`.

## 3. Top 5 Falsifiable Experiments (Status)
1. **PAL + MLP-Only LoRA vs. Bare Quantized CoT** (2 GB Cortex-A55, `1,200 MB` cgroup cap) — *PAL & self-repair implemented in `src/reasoning/preserver.py`*.
2. **PM-KVQ & `K4V2` Downscaling on 0.6B/1.7B CPU** — *`K4V2` & `PM-KVQ` implemented in `src/memory/kv_manager.py`*.
3. **Flash-Backed Hybrid RAG (`FTS5` + `1-bit sqlite-vec` RRF)** — *`FlashFTS5KnowledgeStore` + RRF implemented in `src/knowledge/fts5_store.py`*.
4. **RL-Stabilized TIR (`SimpleTIR`) on 0.5B Instruct** — *Pending GPU training run*.
5. **Stage-Aware CPU–NPU Placement & Differential Power** — *Pending heterogeneous SoC hardware*.
