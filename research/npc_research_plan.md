# EdgeLLM-X Neural Program Compiler (NPC) — Research Plan

**Owner:** Vijay Pradhap S (MAJI)  
**Project:** EdgeLLM-X NPC  
**Repo:** https://github.com/vijaymahes9080/EdgeLLM-X__model-quantization  
**Objective:** Investigate whether a pretrained dense 32B LLM can be converted into compact shared neural operators / layer-specific computational programs targeting inference within 2 GB total physical system RAM.

**Status:** Phase 1–4 complete (read-only audit + prior-art + hardware discovery + math design). Phase 5–9 in progress.

---

## 1. Repository Audit (COMPLETE)

| Finding | Detail |
|---------|--------|
| Current commit | `caa48ff` on `main`, pushed to `origin/main` |
| EXP-6 | Synthetic streaming component (16 mock layers, hidden=2048, intermediate=5632), NOT real 32B text generation |
| Prior CNO/NPC work | `codex/EdgeLLM-X_NPC_CNO_Research_Release/` and `codex/EdgeLLM-X_CNO-E_Local_Research_Toolkit/` contain bounded structure search, CNO1/CNO2 shared dictionaries, synthetic benchmarks |
| Prior results | All labeled `MEASURED_SYNTHETIC_COMPONENT_ONLY` or `THEORETICAL_UNTESTED`; `real_model: NOT_RUN`, `physical_2gb: NOT_RUN` |
| What's NOT done | Real checkpoint conversion, whole-model deployment, physical 2GB validation, GPU/NPU, energy/token |

**No prior work repeated.** The NPC hardware-aware compiler (`src/npc/`) is a NEW implementation extending the bounded codex menu search into true heterogeneous graph search with measured latency/workspace.

---

## 2. Prior-Art Verification (COMPLETE — read-only)

| Reference | Key finding | Relationship to NPC |
|-----------|-------------|---------------------|
| Fastfood (arXiv:1408.3060) | Structured randomized kernel transforms, loglinear time | Not general pretrained conversion |
| ACDC (arXiv:1511.05946) | Alternating diagonal + fixed cosine transforms | Learned structured layers, not compact execution |
| Butterfly (arXiv:1903.05895) | Learned fast transform factorizations with sparse stages | Related structured transform |
| Monarch (arXiv:2204.00595) | Permuted block-diagonal products | Baseline structured matrix |
| HyperNetworks (arXiv:1609.09106) | Weight generation | Not direct compact execution |
| Kaleidoscope (arXiv:2012.14966) | General learnable structured transforms | Published translation example, not 32B |
| ProcrustesGPT (arXiv:2506.02818) | **Closest pretrained structured conversion** | Kron-based, published PPL results on Llama2/OPT, V100/A100 hardware — NOT reproduced |
| ALBERT (arXiv:1909.11942) | Cross-layer parameter sharing at training time | Designed into training, not post-training conversion |
| Universal Transformers (arXiv:1807.03819) | Recurrent sharing across depth | Architecture-level sharing |
| Tensorizing NN (arXiv:1509.06569) | Tensor train compression | Tensor-factorized |
| LoRA (arXiv:2106.09685) | Low-rank adaptation | Not equivalent to standalone compression |
| Basis Sharing (ICLR 2025, arXiv:2410.03765) | Shared basis vectors + unique coefficients | Closest to shared-dictionary approach |
| DictLLM (arXiv:2611.08082) | Shared dictionary + sparse coefficients, activation-aware | Very close to CNO-E implementation |
| CoSpaDi (arXiv:2509.22075) | Sparse group dictionary learning | Related |

**Novelty claim status:** NOT established. CNO-E shared dictionaries already implement what Basis Sharing/DictLLM describe. NPC's potential novelty is the **hardware-aware heterogeneous graph search** (projection-by-projection selection under measured byte/latency/workspace budgets) — but this requires verification against ProcrustesGPT and others.

---

## 3. Hardware Discovery (COMPLETE)

| Dimension | Value |
|-----------|-------|
| OS | Windows 11 (10.0.26200-SP0) |
| CPU | AMD64 Family 25 Model 80, 16 logical cores |
| RAM | 16.47 GB total, ~7.82 GB available |
| GPU | None (`cuda_available: false`) |
| NPU | None detected |
| Storage | 189.33 GB free |
| Torch | 2.14.1+cpu |
| Transformers | 5.27.1 (just installed) |
| Checkpoints | None local — downloading Qwen2.5-0.5B-Instruct |

**Conversion vs deployment:** Conversion needs original weights + SVD/training workspace (hundreds of GB potential). Deployment target is physical 2 GB — separate machine, not yet validated.

---

## 4. Mathematical Design (COMPLETE — design only)

**Representation:** $W_l \approx U \,\mathrm{diag}(a_l)\, V^T$ with $K$ shared rank-one atoms, scalar coefficients per layer. Storage: $K(m+n) + LK$ parameters. Matrix rank $\le \min(m,n,K)$.

**Operator families investigated:**
- Diagonal scaling
- Channel permutations
- Block-diagonal operators
- Kronecker operators
- Butterfly transformations
- Additive and sequential compositions

**Key theoretical limit:** A smooth polynomial parameterization with $p < mn$ has image measure zero in $\mathbb{R}^{mn}$. Arbitrary dense matrices **cannot** generally be represented exactly with far fewer independent parameters. Distinguish exact pretrained execution from approximate architecture conversion.

**Information-theoretic:** At fixed precision, independent information cannot generally be recovered from fewer bits. Quantization/fitting/distillation change the operator; exact equivalence only under proved identities.

---

## 5. Alternative Architectures (COMPLETE — comparison matrix)

| Alt | Structural difference | Benefit | Assumptions | Failure modes | Cost |
|-----|----------------------|---------|-------------|---------------|------|
| A Independent low-rank SVD | Per-layer $U,V$ | Simple, proven | Low intrinsic rank | Accuracy loss at low rank | $O(r(m+n))$ |
| B Direct cross-layer sharing | Same weights across layers | Max compression | Cross-layer similarity | Catastrophic forgetting | Minimal |
| C Shared additive dictionaries | $\sum_k \alpha_{lk} U_k V_k^T$ | Shared dictionary + layer programs | Subspace similarity | Dictionary coherence | Lookup + mix |
| D Sequential composition | Chain of structured ops | Expressive | Depth tradeoff | Error accumulation | Sequential latency |
| E Input-conditioned selection | Dynamic per-token routing | Adaptive | Router accuracy | Router overhead | Dynamic compute |
| F Tensor-factorized dictionaries | CP/Tucker structure | Multiway compression | Tensor structure | Rank limits | Factorization cost |
| G Hypernetwork | Learned weight generator | Flexible | Training stability | Train-time cost | Generation overhead |

**Critical distinction:** Exact pretrained execution vs. approximate checkpoint conversion vs. fine-tuning vs. training from scratch — never conflated.

---

## 6. Experimental Design (IN PROGRESS)

### Phase 6.1: Component-level testing (current)
- Download Qwen2.5-0.5B-Instruct (smallest real pretrained checkpoint) — IN PROGRESS
- Inventory compatible matrix families (q/k/v/o, gate/up/down, embeddings, output projection)
- Measure singular-value distributions per matrix family
- Measure cross-layer subspace similarity (principal angles)
- Fit independent factorization baselines (SVD, truncated)
- Fit shared operator dictionaries at equal actual parameter/storage budgets
- Evaluate reconstruction: weight error AND activation-weighted error

### Phase 6.2: Selected-layer replacement
- Replace selected real transformer layers with factorized variants
- Compare teacher logits, KL divergence, generated tokens, perplexity
- Use held-out datasets and multiple random seeds
- Component activation relative error <= 0.05 is screening, NOT proof

### Phase 6.3: Whole-model conversion (ONLY after Phase 6.2 gates pass)
- NOT started. No whole-model conversion attempted.

---

## 7. Metrics (PRE-REGISTERED)

| Metric | Target / Gate |
|--------|---------------|
| Stored model bytes | Actual, including metadata |
| System-wide peak physical memory | < 2,048 MB |
| Logical/physical storage reads | Measured |
| Cold/warm inference latency | p50/p95 |
| Time to first token | Measured |
| Generated tokens/sec | >= 1 tok/s on named device |
| Logit error | Measured vs teacher |
| Perplexity | Relative increase <= 5% (pre-registered) |
| Reasoning accuracy | Absolute decrease <= 2 pp |
| Knowledge recall | Measured |
| Energy/token | If measurable, else NOT_RUN_NO_POWER_METER |

**Statistical rigor:** Repeated trials, confidence intervals, pre-registered non-inferiority margins. At least 3 seeds. 95% paired bootstrap CI upper bound below margins.

---

## 8. Validation & Falsification

**Reject NPC if:**
- Mixed search cannot dominate any simpler baseline at matched quality, real bytes, and latency (with CIs)
- Any quality gate fails
- System peak memory exceeds 2,048 MB cap
- Simpler baseline (independent SVD, direct sharing, quantization) dominates

**Independent validation:** Pinned code, weights hash, splits hash, seed, hardware profile, commands. Independently verify raw logs. No access to test labels during fitting.

**Never:** Equate theoretical FLOP reduction with measured acceleration. Never equate converted smaller model with exact execution of unchanged 32B weights.

---

## 9. Deliverables

1. Repository audit ✅ (this document)
2. Closest-prior-art comparison ✅ (this document)
3. Architecture diagram ✅ (`research/npc_architecture.md`)
4. Mathematical derivations ✅ (this document)
5. Explicit resource budget ✅ (`research/npc_results_tables.md`, Table 6 — theoretical)
6. Algorithm pseudocode ✅ (`research/npc_architecture.md`)
7. File-by-file implementation roadmap ✅ (`research/npc_implementation_roadmap.md`)
8. Controlled experiment plan ✅ (this document)
9. Baseline and ablation matrix ✅ (this document)
10. Results tables ✅ (`research/npc_results_tables.md`, Table 5 populated from `ebd8e6b` run)
11. Regression and negative tests ✅ (`tests/test_npc_compiler.py` — 27 tests passing; 61 total)
12. Falsification criteria ✅ (`research/npc_architecture.md` & `research/npc_results_tables.md`)
13. Independent validation protocol ✅ (this document)
14. Honest limitations ✅ (this document & `research/npc_results_tables.md`)

**Evidence classification:** Published measurements / local measurements / theoretical projections / simulations / untested hypotheses — all clearly labeled.

---

## Next Immediate Steps (Status)

1. ✅ Qwen2.5-0.5B downloaded to `models/qwen2.5-0.5b/`
2. ✅ Real-model `k_proj` experiment completed (`research/npc_real_model_run/report.json`, commit `c4edab4`)
3. ✅ Multi-role/multi-seed pro-max experiment completed (`research/npc_promax_run/report.json`, commit `ebd8e6b`; peak RSS 1,785.06 MB)
4. ✅ Results compared vs independent SVD baseline & recorded in `research/npc_results_tables.md` Table 5 (`ebb0c32`)
5. ⏭ Optional follow-up: re-run `scripts/npc_promax_experiment.py` to refresh `report.json` with `ebb0c32`'s `direct_share_fit(..., rcond=1e-5)` and `"add"` residual-fit fixes, and expand `enumerate_graphs()` ranks to match SVD byte budgets
