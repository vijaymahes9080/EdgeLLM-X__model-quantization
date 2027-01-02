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

## Table 5: NPC Pro-Max Real-Model Results (LOCAL_MEASUREMENT — Qwen2.5-0.5B)

**Source:** `research/npc_promax_run/report.json` (`status: COMPONENT_EVALUATED`, 7 roles × 6 layers × 3 seeds = 126 runs, CPU-only, peak RSS **1,785.06 MB**).  
**Baseline teacher perplexity:** `11.6337` (70 held-out tokens).  
**Candidate distribution (126 seed runs):** `lowrank_r8`: 108, `kron_g2`: 18.  
**Classification:** **REAL SELECTED-PROJECTION EXPERIMENT ONLY** — NOT whole-model conversion, NOT 32B deployment, NOT compact runtime.

| Role | Layer | Best NPC | NPC Err | NPC Bytes | Latency (µs) | SVD Err | SVD Bytes | SVD Rank | Direct-Share Err | KL/tok | Argmax Agr | PPL Rel Inc | NPC Dom? | SVD Dom? |
|------|-------|----------|---------|-----------|--------------|---------|-----------|----------|------------------|--------|------------|-------------|----------|----------|
| q_proj | 0 | lowrank_r8 | 0.047699 | 57,348 | 13.3 | 0.000035 | 3,211,264 | 448 | 836.994324 | 0.0289 | 0.9714 | +6.08% | False | False |
| q_proj | 1 | lowrank_r8 | 0.388573 | 57,348 | 16.1 | 0.017536 | 3,211,264 | 448 | 37,876.535156 | 0.0165 | 0.9286 | +1.51% | False | False |
| q_proj | 2 | lowrank_r8 | 0.451651 | 57,348 | 12.4 | 0.022454 | 3,211,264 | 448 | 50,935.059896 | 0.0261 | 0.9000 | -1.56% | False | False |
| q_proj | 3 | lowrank_r8 | 0.414982 | 57,348 | 12.5 | 0.009689 | 3,211,264 | 448 | 37,541.535156 | 0.0086 | 0.9429 | -4.57% | False | False |
| q_proj | 4 | lowrank_r8 | 0.247179 | 57,348 | 13.2 | 0.020623 | 3,211,264 | 448 | 38,087.617188 | 0.0123 | 0.9286 | -4.36% | False | False |
| q_proj | 5 | lowrank_r8 | 0.361482 | 57,348 | 14.0 | 0.019196 | 3,211,264 | 448 | 62,695.410156 | 0.0230 | 0.9571 | -2.52% | False | False |
| k_proj | 0 | lowrank_r8 | 0.030849 | 32,772 | 9.9 | 0.000062 | 458,752 | 112 | 1,219.620728 | 0.1329 | 0.9571 | +8.94% | False | False |
| k_proj | 1 | lowrank_r8 | 0.416991 | 32,772 | 12.7 | 0.006424 | 458,752 | 112 | 19,609.837891 | 0.0268 | 0.9429 | +4.42% | False | False |
| k_proj | 2 | lowrank_r8 | 0.470093 | 32,772 | 8.8 | 0.011779 | 458,752 | 112 | 23,456.444010 | 0.0216 | 0.9143 | +2.68% | False | False |
| k_proj | 3 | lowrank_r8 | 0.427911 | 32,772 | 11.6 | 0.002277 | 458,752 | 112 | 17,530.485677 | 0.0073 | 0.9429 | -2.20% | False | False |
| k_proj | 4 | lowrank_r8 | 0.213148 | 32,772 | 9.7 | 0.005928 | 458,752 | 112 | 22,386.958984 | 0.0110 | 0.9429 | -2.56% | False | False |
| k_proj | 5 | lowrank_r8 | 0.292306 | 32,772 | 11.2 | 0.007605 | 458,752 | 112 | 35,174.986979 | 0.0223 | 0.9143 | -0.24% | False | False |
| v_proj | 0 | lowrank_r8 | 0.446678 | 32,772 | 9.8 | 0.021523 | 458,752 | 112 | 97,217.057292 | 0.3432 | 0.8286 | +51.20% | False | False |
| v_proj | 1 | lowrank_r8(2)/kron_g2(1) | 0.712779 | 60,085 | 23.0 | 0.134922 | 458,752 | 112 | 24,747.085938 | 0.1814 | 0.8429 | +25.91% | False | False |
| v_proj | 2 | lowrank_r8 | 0.641135 | 32,772 | 11.8 | 0.108430 | 458,752 | 112 | 25,085.173828 | 0.1662 | 0.8571 | +20.18% | False | False |
| v_proj | 3 | lowrank_r8(2)/kron_g2(1) | 0.640554 | 60,085 | 20.2 | 0.140548 | 458,752 | 112 | 16,863.089844 | 0.0217 | 0.9571 | +1.56% | False | False |
| v_proj | 4 | lowrank_r8 | 0.410833 | 32,772 | 14.2 | 0.171306 | 458,752 | 112 | 6,397.687012 | 0.0631 | 0.9286 | -6.57% | False | False |
| v_proj | 5 | lowrank_r8 | 0.518843 | 32,772 | 11.0 | 0.276561 | 458,752 | 112 | 9,678.696289 | 0.0828 | 0.8714 | -6.25% | False | False |
| o_proj | 0 | lowrank_r8 | 0.120510 | 57,348 | 13.2 | 0.002976 | 3,211,264 | 448 | 19,762.034505 | 0.7025 | 0.7000 | +63.11% | False | False |
| o_proj | 1 | lowrank_r8 | 0.262682 | 57,348 | 17.6 | 0.020221 | 3,211,264 | 448 | 21,328.505208 | 0.1229 | 0.8286 | +14.09% | False | False |
| o_proj | 2 | lowrank_r8 | 0.516353 | 57,348 | 18.8 | 0.031692 | 3,211,264 | 448 | 30,468.949219 | 0.1132 | 0.8571 | +10.69% | False | False |
| o_proj | 3 | kron_g2(2)/lowrank_r8(1) | 0.617540 | 554,342 | 99.2 | 0.036657 | 3,211,264 | 448 | 27,973.433594 | 0.0108 | 0.9571 | -1.86% | False | False |
| o_proj | 4 | lowrank_r8 | 0.561687 | 57,348 | 14.9 | 0.046975 | 3,211,264 | 448 | 30,045.985026 | 0.0420 | 0.9143 | -4.58% | False | False |
| o_proj | 5 | lowrank_r8 | 0.393985 | 57,348 | 12.3 | 0.058809 | 3,211,264 | 448 | 24,578.457031 | 0.0315 | 0.9429 | -2.28% | False | False |
| gate_proj | 0 | lowrank_r8 | 0.383718 | 184,324 | 41.0 | 0.034214 | 17,418,240 | 756 | 69,087.513021 | 4.1959 | 0.3286 | +4533.96% | False | False |
| gate_proj | 1 | lowrank_r8 | 0.377127 | 184,324 | 43.9 | 0.027277 | 17,418,240 | 756 | 62,368.772135 | 0.3781 | 0.7429 | +49.10% | False | False |
| gate_proj | 2 | lowrank_r8 | 0.396914 | 184,324 | 28.1 | 0.034658 | 17,418,240 | 756 | 63,405.562500 | 0.3882 | 0.6857 | +57.09% | False | False |
| gate_proj | 3 | lowrank_r8 | 0.107185 | 184,324 | 44.4 | 0.093341 | 17,418,240 | 756 | 18,883.207031 | 0.4308 | 0.6143 | +58.55% | False | False |
| gate_proj | 4 | lowrank_r8 | 0.242658 | 184,324 | 28.7 | 0.031090 | 17,418,240 | 756 | 47,341.720052 | 0.2125 | 0.8143 | +15.26% | False | False |
| gate_proj | 5 | lowrank_r8 | 0.121171 | 184,324 | 27.7 | 0.017109 | 17,418,240 | 756 | 21,977.901693 | 0.2595 | 0.8286 | +22.09% | False | False |
| up_proj | 0 | lowrank_r8(2)/kron_g2(1) | 0.780916 | 1,575,605 | 328.2 | 0.133613 | 17,418,240 | 756 | 4,115.978841 | 6.5165 | 0.0714 | +98146.95% | False | False |
| up_proj | 1 | kron_g2 | 0.775717 | 4,358,168 | 732.2 | 0.097854 | 17,418,240 | 756 | 3,874.572591 | 0.3113 | 0.8286 | +24.74% | False | False |
| up_proj | 2 | lowrank_r8 | 0.414130 | 184,324 | 37.9 | 0.053732 | 17,418,240 | 756 | 1,849.863525 | 0.6034 | 0.6857 | +80.87% | False | False |
| up_proj | 3 | lowrank_r8 | 0.322853 | 184,324 | 29.0 | 0.470489 | 17,418,240 | 756 | 1,474.845093 | 0.2839 | 0.8000 | +30.42% | True | False |
| up_proj | 4 | lowrank_r8(2)/kron_g2(1) | 0.723758 | 1,575,605 | 255.0 | 0.126790 | 17,418,240 | 756 | 3,246.808024 | 0.1791 | 0.7857 | +40.88% | False | False |
| up_proj | 5 | lowrank_r8 | 0.654607 | 184,324 | 36.5 | 0.126753 | 17,418,240 | 756 | 3,151.747965 | 0.3146 | 0.7857 | +14.65% | False | False |
| down_proj | 0 | kron_g2 | 0.616473 | 4,358,168 | 914.0 | 0.028517 | 17,418,240 | 756 | 450,198.364583 | 4.5781 | 0.1143 | +13990.42% | False | False |
| down_proj | 1 | kron_g2 | 0.683983 | 4,358,168 | 919.2 | 0.073358 | 17,418,240 | 756 | 1,361,879.208333 | 0.3702 | 0.7714 | +32.29% | False | False |
| down_proj | 2 | lowrank_r8 | 0.000840 | 184,324 | 24.2 | 0.069070 | 17,418,240 | 756 | 682.284566 | 0.3638 | 0.7286 | +60.08% | True | False |
| down_proj | 3 | lowrank_r8 | 0.000280 | 184,324 | 19.7 | 0.069377 | 17,418,240 | 756 | 611.638458 | 0.2543 | 0.7857 | +28.33% | True | False |
| down_proj | 4 | kron_g2 | 0.674100 | 4,358,168 | 897.6 | 0.040038 | 17,418,240 | 756 | 973,799.625000 | 0.2173 | 0.8143 | +28.91% | False | False |
| down_proj | 5 | lowrank_r8 | 0.295649 | 184,324 | 20.0 | 0.068175 | 17,418,240 | 756 | 452,582.864583 | 0.2713 | 0.7857 | +8.57% | False | False |

**Summary:**
- NPC dominates SVD: **3/42** (`up_proj/3`, `down_proj/2`, `down_proj/3`).
- SVD dominates NPC: **0/42** (NPC's enumerated menu caps `lowrank` at `r=8`, so NPC uses far fewer bytes than SVD's full single-layer dense budget `r=112..756`; thus neither strictly dominates on the other 39/42 pairs).
- Direct-share baseline in `report.json` (generated at commit `ebd8e6b`) exhibits massive error (`611.6`–`1,361,879.2`) because unregularized `pinv(sum_l C_l)` (`rcond=1e-15`) inverted float32 rounding-noise eigenvalues (`~1e-6`) on rank-deficient cross-layer covariance. `direct_share_fit()` has since been fixed to use `rcond=1e-5`, and `"add"` in `_fit_graph()` has been fixed to fit residual targets; the full 13m44s Qwen2.5-0.5B run has **not** yet been re-executed with those two fixes.
- Perplexity rel increase ≤ 5%: **16/42 pass, 26/42 fail** (large blowups on early MLP projections: `gate_proj/0`, `up_proj/0`, `down_proj/0`).
- No `block` operator reported 12 bytes (`block_12_bytes_bugs = 0`). `direct_share_fit` completed without `TypeError`.

**Falsification rule:** NPC rejected if ANY pre-registered criterion fails. Under the current menu (`lowrank` capped at `r=8`), NPC is **REJECTED / NOT ESTABLISHED** (fails perplexity, activation error, and broad SVD dominance).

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

| Criterion | Threshold | Measured / Status | Verdict |
|-----------|-----------|-------------------|---------|
| Perplexity relative increase | ≤ 5% | 16/42 pass, 26/42 fail (up to +98,146.95% on `up_proj/0`) | ❌ FAIL |
| Reasoning/factual exact-match decrease | ≤ 2 percentage points | Not run (component-level only) | ⏭️ NOT_RUN |
| 95% paired bootstrap CI upper bound | Below margins | Not computed (3 seeds, 70 held-out tokens) | ⏭️ NOT_RUN |
| Component activation relative error | ≤ 0.05 (screening only) | 4/42 pass (`q_proj/0`, `k_proj/0`, `down_proj/2`, `down_proj/3`) | ❌ FAIL |
| System peak physical memory | < 2,048 MB | 1,785.06 MB peak RSS | ✅ PASS |
| Generated tokens/sec | ≥ 1 tok/s on named device | Not run (single-projection component run) | ⏭️ NOT_RUN |
| NPC dominates SVD at matched bytes | YES required | 3/42 NPC dominates SVD; 0/42 SVD dominates NPC (unmatched menu cap `r≤8`) | ❌ FAIL |

**Overall Verdict:** **REJECTED under current operator menu.** Reject NPC if ANY criterion fails. Re-evaluation requires higher-rank/matched-budget operator enumeration, regularized cross-layer sharing, and full-model benchmarks. No novelty established without verification against ProcrustesGPT/Basis Sharing/DictLLM.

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
| File-by-file roadmap | ✅ COMPLETE | research/npc_implementation_roadmap.md |
| Controlled experiment plan | ✅ COMPLETE | research/npc_research_plan.md (Phase 6) |
| Baseline and ablation matrix | ✅ COMPLETE | research/npc_research_plan.md (Table 5 alternatives) |
| Blank results tables | ✅ COMPLETE | this document |
| Regression and negative tests | ✅ COMPLETE | tests/test_npc_compiler.py (27 tests) |
| Falsification criteria | ✅ COMPLETE | research/npc_architecture.md (Table 7) |
| Independent validation protocol | ✅ COMPLETE | research/npc_research_plan.md (Phase 8) |
| Honest limitations | ✅ COMPLETE | research/npc_research_plan.md |

---

**Evidence labels used throughout:** PUBLISHED / LOCAL_MEASUREMENT / THEORETICAL_PROJECTION / SIMULATION / UNTESTED_HYPOTHESIS

**Never:** equate theoretical FLOP reduction with measured acceleration; equate converted smaller model with exact execution of unchanged 32B weights; present quantization/streaming/caching as primary innovation.
