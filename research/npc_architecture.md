# EdgeLLM-X NPC Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    EDGE-LLM-X Neural Program Compiler (NPC)                  │
└─────────────────────────────────────────────────────────────────────────────┘

┌──────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│   STEP 1     │     │   STEP 2     │     │   STEP 3     │     │   STEP 4     │
│Tensor Inventory│──▶│Activation Capture│──▶│Graph Search  │──▶│Global Alloc │
│  (per layer)  │     │  (calibration) │     │ (per proj)   │     │ (knapsack) │
└──────────────┘     └──────────────┘     └──────────────┘     └──────────────┘
                                                      │
                                                      ▼
                                              ┌──────────────┐
                                              │   STEP 5     │
                                              │ Pareto Filter│
                                              │  + Freeze    │
                                              └──────────────┘
                                                      │
                                                      ▼
                                              ┌──────────────┐
                                              │   STEP 6     │
                                              │ Real-layer   │
                                              │ replacement  │
                                              │ + KL/PPL     │
                                              └──────────────┘
                                                      │
                                                      ▼
                                              ┌──────────────┐
                                              │   STEP 7     │
                                              │ Falsification│
                                              │  (reject if  │
                                              │  simpler     │
                                              │  baseline    │
                                              │  dominates)  │
                                              └──────────────┘

─────────────────────────────────────────────────────────────────────────────
OPERATOR PRIMITIVES (direct factorized execution, no dense materialization)
─────────────────────────────────────────────────────────────────────────────

  DIAG:  y = diag(s) · x                    params: n scalars
         work:    n multiplications
         bytes:   4n

  PERM:  y = x[π]                           params: n int32 indices
         work:    n gathers
         bytes:   4n

  BLOCK: y = block_diag(B_1,...,B_g) · x    params: g·a·b floats
         work:    g·a·b MACs
         bytes:   4·g·a·b

  KRON:  y = (A ⊗ B) · x                    params: |A|+|B| floats
         A:(p,q), B:(r,s), x:(q·s,batch) → (p·r,batch)
         work:    p·q·s + p·r·s MACs
         bytes:   4·(p·q + r·s)

  BUTTERFLY: y = H · P · x (log2 n stages)  params: 2n floats per stage
         work:    2n·log2(n) MACs
         bytes:   4·2n·log2(n)

  LOWRANK: y = U · (V^T · x)                params: r(m+n) floats
         u:(m,r), v:(n,r)
         work:    r(m+n) MACs
         bytes:   4·r(m+n)

  SEQ:   y = f_k(...f_2(f_1(x)))            additive composition of branches
  ADD:   y = Σ_i f_i(x)                     parallel branches summed

─────────────────────────────────────────────────────────────────────────────
SEARCH SPACE (per projection matrix W ∈ R^(m×n))
─────────────────────────────────────────────────────────────────────────────

  For each graph type G ∈ {diag, block(g=2,4,8,16), kron(g=2,4),
                          butterfly (square pow2), seq, add, lowrank(r=2,4,8)}:
    1. Fit coefficients on calibration activations X_cal
       (activation-weighted least squares / whitened SVD)
    2. Measure selection error on held-out X_sel
    3. Measure actual latency on target hardware
    4. Measure workspace bytes
    5. Serialize to NPC2 portable format
    6. Reject if over byte budget

─────────────────────────────────────────────────────────────────────────────
PARETO FILTER (minimize: bytes, error, latency, workspace)
─────────────────────────────────────────────────────────────────────────────

  Candidate A dominates B iff:
    A.bytes ≤ B.bytes AND A.error ≤ B.error AND A.latency ≤ B.latency AND
    A.workspace ≤ B.workspace AND at least one strict inequality

  Keep only nondominated candidates per projection.

─────────────────────────────────────────────────────────────────────────────
GLOBAL ALLOCATION (multiple-choice knapsack under memory cap)
─────────────────────────────────────────────────────────────────────────────

  For each projection p, pick one candidate c_p from its Pareto set.
  Constraint: Σ_p bytes(c_p) ≤ memory_cap_bytes
  Objective: minimize Σ_p error(c_p)

  Greedy: sort projections by potential impact, pick best feasible
  candidate per projection. Exact DP is exponential; left as future work.

─────────────────────────────────────────────────────────────────────────────
FALSIFICATION CRITERIA (pre-registered)
─────────────────────────────────────────────────────────────────────────────

  REJECT NPC if ANY of the following holds:

  1. Mixed search cannot dominate independent SVD at matched quality,
     real bytes, and latency (with 95% CIs).

  2. Any quality gate fails:
     - Perplexity relative increase > 5%
     - Reasoning/factual exact-match absolute decrease > 2 percentage points

  3. System peak physical memory > 2,048 MB cap.

  4. Simpler baseline (independent SVD, direct sharing, quantization)
     dominates NPC at matched quality.

  5. Independent reproduction fails (pinned code, weights hash, splits hash,
     seed, hardware profile, commands must reproduce raw logs).

─────────────────────────────────────────────────────────────────────────────
EVIDENCE CLASSIFICATION
─────────────────────────────────────────────────────────────────────────────

  All results labeled as one of:
  - PUBLISHED: from peer-reviewed papers (Fastfood, Monarch, Basis Sharing,
    DictLLM, ProcrustesGPT, etc.) — NOT reproduced locally
  - LOCAL_MEASUREMENT: measured on this host (Windows 11, AMD64 16-core,
    16.47 GB RAM, CPU-only, torch 2.14.1+cpu)
  - THEORETICAL_PROJECTION: analytical calculation, not produced
  - SIMULATION: synthetic matrix fixtures, not real text generation
  - UNTESTED_HYPOTHESIS: proposed but not yet verified

  NEVER: equate theoretical FLOP reduction with measured acceleration.
  NEVER: equate converted smaller model with exact execution of unchanged 32B weights.
  NEVER: present conventional quantization/streaming/caching as primary innovation.

─────────────────────────────────────────────────────────────────────────────
FILE LAYOUT
─────────────────────────────────────────────────────────────────────────────

  src/npc/__init__.py          — package exports
  src/npc/hardware_aware_compiler.py — compiler core (OpNode, search, Pareto,
                                   knapsack, NPC2 serialization)
  tests/test_npc_compiler.py   — 27 unit tests (diag, block, kron, butterfly,
                                   lowrank, seq, add residual fit, Pareto,
                                   NPC2 serialization, hardware profile,
                                   roofline, direct_share_fit)
  scripts/npc_real_model_experiment.py — single-role real model experiment
  scripts/npc_promax_experiment.py — multi-role/multi-seed pro-max experiment
  research/npc_research_plan.md  — phases 1-9 research plan
  research/npc_architecture.md   — this document
  research/npc_implementation_roadmap.md — file-by-file implementation roadmap
  research/npc_results_tables.md — measured results tables (Tables 1-8)
  research/npc_real_model_run/report.json — real model results
  research/npc_promax_run/report.json — pro-max results (generated at ebd8e6b;
                                        re-run pending for ebb0c32 fixes)
