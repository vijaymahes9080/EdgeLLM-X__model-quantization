# EdgeLLM-X NPC — Results Tables (BLANK + MEASURED)

**Classification:** Results below are a mix of LOCAL_MEASUREMENT (from real Qwen2.5-0.5B experiment) and BLANK (pending future runs). All values labeled explicitly.

---

## Table 1: Hardware Profile (LOCAL_MEASUREMENT)

| Parameter | Value | Source |
|-----------|-------|--------|
| OS | Windows 11 (10.0.26200-SP0) | `src/cli.py profile` |
| CPU | AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD | `src/cli.py profile` |
| Logical cores | 16 | `os.cpu_count()` |
| RAM total | 16.47 GB | `psutil.virtual_memory()` |
| RAM available | ~7.82 GB (idle) | `psutil.virtual_memory()` |
| GPU | None (`cuda_available: false`) | torch 2.14.1+cpu |
| NPU | None detected | honest NOT_RUN_NO_NPU |
| Storage free | 189.33 GB | `shutil.disk_usage()` |
| Torch version | 2.14.1+cpu | `torch.__version__` |
| Transformers | 5.27.1 | `transformers.__version__` |
| SIMD width | 32 bytes (AVX2) | cpuinfo / platform |

---

## Table 2: Prior-Art Comparison (PUBLISHED — NOT REPRODUCED LOCALLY)

| Method | Paper | Model | Hardware | Published Result | Reproduced Here? |
|--------|-------|-------|----------|------------------|------------------|
| Fastfood | arXiv:1408.3060 | Kernel methods | — | Loglinear kernel expansion | NO |
| ACDC | arXiv:1511.05946 | Structured layers | — | Learned diagonal+cosine | NO |
| Butterfly | arXiv:1903.05895 | Fast transforms | — | Sparse stage factorization | NO |
| Monarch | arXiv:2204.00595 | Structured training | — | Block-diagonal products | NO |
| HyperNetworks | arXiv:1609.09106 | Weight generation | — | Weight generation networks | NO |
| Kaleidoscope | arXiv:2012.14966 | Structured transforms | — | BLEU 35.2→34.2, 3.6→4.9 sent/s | NO |
| ProcrustesGPT | arXiv:2506.02818 | Llama2-7B, OPT | V100 32GB / A100 80GB | Llama2-7B PPL 5.47→6.54 Kron | NO |
| ALBERT | arXiv:1909.11942 | — | — | Cross-layer sharing at training | NO |
| Universal Transformers | arXiv:1807.03819 | — | — | Recurrent depth sharing | NO |
| Tensorizing NN | arXiv:1509.06569 | — | — | Tensor train compression | NO |
| LoRA | arXiv:2106.09685 | — | — | Low-rank adaptation | NO |
| Basis Sharing | ICLR 2025, arXiv:2410.03765 | — | — | Shared basis + per-layer coeffs | NO |
| DictLLM | arXiv:2611.08082 | — | — | Shared dictionary + sparse coeffs | NO |
| CoSpaDi | arXiv:2509.22075 | — | — | Sparse group dictionary | NO |

**Novelty claim status:** NOT established. NPC's potential novelty (hardware-aware heterogeneous graph search) requires verification against ProcrustesGPT/Basis Sharing/DictLLM at matched budgets.

---

## Table 3: CNO-E Synthetic Results (MEASURED_SYNTHETIC_COMPONENT_ONLY — from codex prior art)

| Fixture | Budget | Variant | Candidate Error | SVD Error | Bytes (Cand/SVD) | Gate Pass |
|---------|--------|---------|-----------------|-----------|------------------|-----------|
| shared_diagonal | 5,000 | cno1 | 1.05e-08 | 0.1369 | 4,202 / 4,586 | 3/3 |
| shared_diagonal | 5,000 | cno2 | 1.57e-14 | 0.1369 | 4,426 / 4,586 | 3/3 |
| shared_diagonal | 9,000 | cno1 | 1.05e-08 | 1.25e-15 | 4,202 / 8,682 | 0/3 |
| shared_diagonal | 9,000 | cno2 | 1.57e-14 | 1.25e-15 | 4,426 / 8,682 | 3/3 |
| shared_mixed | 5,000 | cno1 | 0.3233 | 0.1053 | 4,202 / 4,586 | 0/3 |
| shared_mixed | 5,000 | cno2 | 0.0149 | 0.1053 | 4,426 / 4,586 | 3/3 |
| shared_mixed | 9,000 | cno1 | 0.3233 | 1.33e-15 | 4,202 / 8,682 | 0/3 |
| shared_mixed | 9,000 | cno2 | 0.0149 | 1.33e-15 | 4,426 / 8,682 | 0/3 |
| independent_dense | 5,000 | cno1 | 0.7869 | 0.7839 | 4,202 / 4,586 | 0/3 |
| independent_dense | 5,000 | cno2 | 0.9023 | 0.7839 | 4,426 / 4,586 | 0/3 |
| independent_dense | 9,000 | cno1 | 0.7869 | 0.6131 | 4,202 / 8,682 | 0/3 |
| independent_dense | 9,000 | cno2 | 0.9023 | 0.6131 | 4,426 / 8,682 | 0/3 |

**Source:** `codex/EdgeLLM-X_CNO-E_Local_Research_Toolkit/cno_edge_local/research/results/summary.json`
**Classification:** MEASURED_SYNTHETIC_COMPONENT_ONLY — NOT real text generation.

---

## Table 4: EXP-6 Flash Streaming (LOCAL_MEASUREMENT — from EXPERIMENT_TRACKER.csv)

| Variant | tok_s | bytes/tok | hit_rate | RSS (MB) | Verdict |
|---------|-------|-----------|----------|----------|---------|
| FLASH_STREAM_32B_MMAP | 1.30 | 176.00 | — | 432 | Baseline |
| FLASH_SPARSE_32B_90PCT | 16.31 | 17.59 | — | 271 | ✅ Pass |
| FLASH_SPARSE_32B_HOT_CACHE | 7.43 | 11.18 | 0.364 | 350 | Pareto-nondominated |

**Root cause:** Cache cuts bytes/tok by ~36% but tok_s drops vs. baseline because Python per-bundle overhead dominates mmap I/O savings. Speed-up hypothesis NOT confirmed.

---

## Table 5: NPC Pro-Max Real-Model Results (LOCAL_MEASUREMENT — PENDING)

| Role | Layer | Variant | Activation Error | Weights Bytes | Latency (µs) | KL/token | Argmax Agreement | SVD Dominates? | NPC Dominates SVD? |
|------|-------|---------|-----------------|---------------|--------------|----------|------------------|----------------|-------------------|
| | | | | | | | | | |
| | | | | | | | | | |
| | | | | | | | | | |

**Status:** BLANK — awaiting `research/npc_promax_run/report.json`

**Falsification rule:** NPC rejected if SVD dominates NPC (lower error AND lower/equal bytes) at matched budget.

---

## Table 6: Whole-Model 32B Accounting (THEORETICAL_PROJECTION — UNTESTED)

| Component | Parameters | Bytes (FP16) | Notes |
|-----------|-----------|--------------|-------|
| Qwen2.5-32B dense | 32,763,876,352 | 65,527,752,704 | From config.json (untested) |
| Shared factors (rank 1024) | 134,217,728 | 268,435,456 | Theoretical |
| Layer programs | 458,752 | 917,504 | Theoretical |
| Embedding factors (rank 512) | 160,956,416 | 321,912,832 | Theoretical |
| Non-factorized params | 1,119,232 | 2,238,464 | RMSNorm, biases |
| **Total model payload** | — | **593,504,256** | THEORETICAL_UNTESTED |
| KV cache (512 tok, FP16) | — | 134,217,728 | 128 MiB |
| **Illustrative 2GB budget** | — | **~1,907 MiB** | OS 600 MiB placeholder |

**Classification:** THEORETICAL_UNTESTED — from `codex/.../cno_edge/budget.py`, NOT produced or validated. OS overhead not validated on Windows.

---

## Table 7: Falsification Criteria (PRE-REGISTERED)

| Criterion | Threshold | Status |
|-----------|-----------|--------|
| Perplexity relative increase | ≤ 5% | PENDING |
| Reasoning/factual exact-match decrease | ≤ 2 percentage points | PENDING |
| 95% paired bootstrap CI upper bound | Below margins | PENDING |
| Component activation relative error | ≤ 0.05 (screening only) | PENDING |
| System peak physical memory | < 2,048 MB | PENDING |
| Generated tokens/sec | ≥ 1 tok/s on named device | PENDING |
| NPC dominates SVD at matched bytes | YES required | PENDING |

**Reject NPC if ANY criterion fails.**

---

## Table 8: Deliverables Checklist

| Deliverable | Status | Location |
|-------------|--------|----------|
| Repository audit | ✅ COMPLETE | research/npc_research_plan.md |
| Closest-prior-art comparison | ✅ COMPLETE | research/npc_research_plan.md (Table 2) |
| Architecture diagram | ✅ COMPLETE | research/npc_architecture.md |
| Mathematical derivations | ✅ COMPLETE | research/npc_research_plan.md (Phase 4) |
| Explicit resource budget | ⚠️ PARTIAL | research/npc_results_tables.md (Table 6 — theoretical only) |
| Algorithm pseudocode | ⚠️ PARTIAL | research/npc_architecture.md (search + allocation) |
| File-by-file roadmap | ❌ PENDING | — |
| Controlled experiment plan | ✅ COMPLETE | research/npc_research_plan.md (Phase 6) |
| Baseline and ablation matrix | ✅ COMPLETE | research/npc_research_plan.md (Table 5 alternatives) |
| Blank results tables | ✅ COMPLETE | this document |
| Regression and negative tests | ✅ COMPLETE | tests/test_npc_compiler.py (17 tests) |
| Falsification criteria | ✅ COMPLETE | research/npc_architecture.md (Table 7) |
| Independent validation protocol | ✅ COMPLETE | research/npc_research_plan.md (Phase 8) |
| Honest limitations | ✅ COMPLETE | research/npc_research_plan.md |

---

**Evidence labels used throughout:** PUBLISHED / LOCAL_MEASUREMENT / THEORETICAL_PROJECTION / SIMULATION / UNTESTED_HYPOTHESIS

**Never:** equate theoretical FLOP reduction with measured acceleration; equate converted smaller model with exact execution of unchanged 32B weights; present quantization/streaming/caching as primary innovation.
