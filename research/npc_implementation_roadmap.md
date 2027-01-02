# EdgeLLM-X NPC — File-by-File Implementation Roadmap

**Classification:** PLANNING / IMPLEMENTATION ROADMAP (not yet executed beyond listed files)

---

## Current State (IMPLEMENTED)

| File | Status | Description |
|------|--------|-------------|
| `src/npc/__init__.py` | ✅ IMPLEMENTED | Package exports: HardwareProfile, OpNode, Candidate, Allocation, probe_hardware, enumerate_graphs, search_projection, allocate_global, serialize_candidate, deserialize_candidate |
| `src/npc/hardware_aware_compiler.py` | ✅ IMPLEMENTED | Compiler core: hardware profiling, OpNode IR, operator primitives (diag, perm, block, kron, butterfly, lowrank, seq, add), activation-weighted fitting, measured latency/workspace, Pareto filtering, global knapsack allocation, NPC2 serialization |
| `tests/test_npc_compiler.py` | ✅ IMPLEMENTED | 27 unit tests (61 total repo tests passing): hardware profile, param bytes, apply correctness (diag/block/kron/lowrank/seq/add), block fit error reduction, residual `add` fit, empty `add` guard, search Pareto property, global allocation, NPC2 serialization roundtrip/portability, roofline, lowrank fit, `direct_share_fit` regularization |
| `scripts/npc_real_model_experiment.py` | ✅ IMPLEMENTED | Single-role (k_proj) real-model experiment on Qwen2.5-0.5B layers 0-3 |
| `scripts/npc_promax_experiment.py` | ✅ IMPLEMENTED | Multi-role/multi-seed pro-max experiment (7 roles × 6 layers × 3 seeds) with SVD and regularized `direct_share_fit(..., rcond=1e-5)` baselines, falsification checks |
| `research/npc_research_plan.md` | ✅ IMPLEMENTED | Phases 1-9 research plan with prior-art, hardware, math design, alternatives, experimental design, metrics, validation, deliverables |
| `research/npc_architecture.md` | ✅ IMPLEMENTED | Architecture diagram, operator primitives, search space, Pareto filter, global allocation, falsification criteria, evidence classification, file layout |
| `research/npc_results_tables.md` | ✅ IMPLEMENTED | Measured results tables (hardware, prior-art, CNO-E synthetic, EXP-6, NPC pro-max Table 5 populated with exact mixed-seed labels, 32B accounting theoretical, falsification criteria, deliverables checklist) |
| `research/npc_promax_run/report.json` | ✅ GENERATED (`ebd8e6b`) | Real selected-projection results (`COMPONENT_EVALUATED`, peak RSS 1,785.06 MB); refresh re-run pending for `ebb0c32` `direct_share_fit` `rcond=1e-5` and `"add"` residual-fit fixes |
| `research/npc_implementation_roadmap.md` | ✅ IMPLEMENTED | This document |

---

## Pending Implementation (NEXT STEPS — gated on authorization)

### P1: Pro-Max Experiment Results (COMPLETED at `ebd8e6b`; optional refresh for `ebb0c32`)
| File | Status / Action |
|------|-----------------|
| `research/npc_promax_run/report.json` | ✅ Generated at `ebd8e6b` (optional re-run to refresh with `ebb0c32` `direct_share_fit(..., rcond=1e-5)` and `"add"` residual-fit fixes) |
| `research/npc_results_tables.md` | ✅ Table 5 filled with measured results from `report.json` and mixed-seed counts |

### P2: Expand Experiment Coverage
| File | Action |
|------|--------|
| `scripts/npc_promax_experiment.py` | Add more roles (embed, lm_head), more layers (7-23), more ranks, mixed-precision |
| `scripts/npc_promax_experiment.py` | Add teacher-guided fine-tuning variant (separate from zero-fine-tune) |
| `scripts/npc_promax_experiment.py` | Add INT4 quantization baseline (conventional comparator) |
| `scripts/npc_promax_experiment.py` | Add statistical confidence intervals (bootstrap) across seeds |

### P3: Whole-Model Conversion (ONLY after P1-P2 gates pass)
| File | Action |
|------|--------|
| `src/npc/whole_model.py` | Whole-model patch: replace ALL projections, handle embeddings, output head, norms, biases |
| `src/npc/runtime.py` | Memory-bounded inference runtime: no dense materialization, operator liveness, activation buffer reuse |
| `scripts/npc_whole_model_eval.py` | Full model evaluation: perplexity, reasoning (GSM8K/ARC), factual recall, tokens/sec, physical RAM |
| `tests/test_whole_model.py` | Whole-model tests: memory cap enforcement, output shape, finite outputs |

### P4: Physical 2GB Validation
| File | Action |
|------|--------|
| `scripts/npc_2gb_validation.py` | Run on physical 2GB device (separate hardware), no swap, no network |
| `research/npc_2gb_results.md` | Document physical RAM, cold/warm TTFT, tokens/sec, power if measurable |

### P5: Independent Validation
| File | Action |
|------|--------|
| `research/npc_reproduction_pack.md` | Pinned code hash, weights hash, splits hash, seed, hardware profile, commands for independent reproducer |
| `tests/test_reproducibility.py` | Deterministic test with fixed seeds across runs |

---

## File Dependencies (build order)

```
src/npc/hardware_aware_compiler.py  (compiler core)
    ↑
src/npc/__init__.py  (exports)
    ↑
tests/test_npc_compiler.py  (unit tests)
    ↑
scripts/npc_real_model_experiment.py  (single-role eval)
    ↑
scripts/npc_promax_experiment.py  (multi-role/multi-seed eval)
    ↑
src/npc/whole_model.py  (whole-model conversion - PENDING GATES)
    ↑
src/npc/runtime.py  (memory-bounded runtime - PENDING GATES)
```

---

## Gating Rules (DO NOT PROCEED WITHOUT PASSING)

| Gate | Condition | Blocker |
|------|-----------|---------|
| G0 | Exact synthetic ops round-trip within FP32 tolerance | P0 |
| G1 | Small real checkpoint: NPC must match/compare against independent SVD at matched bytes | P1 |
| G2 | Non-inferiority: PPL relative increase ≤ 5%, reasoning/factual decrease ≤ 2 pp | P2 |
| G3 | Replace one, then several projections; zero-fine-tune and teacher-guided variants | P3 |
| G4 | Physical 2GB device, no swap/network, ≥1 tok/s | P4 |

**If any gate fails: reject or revise hypothesis. Do not proceed to whole-model conversion.**

---

## Honest Limitations

1. **No novelty established:** NPC's hardware-aware graph search requires verification against ProcrustesGPT/Basis Sharing/DictLLM at matched budgets before any novelty claim.

2. **No 32B equivalence:** All experiments use Qwen2.5-0.5B (494M params). No whole-model 32B conversion attempted or claimed.

3. **No compact deployment:** Real-model experiments replace selected projections only; the full teacher model remains in RAM. Not a physical 2GB deployment test.

4. **CPU-only:** No GPU/NPU acceleration tested. All results are local CPU measurements.

5. **Theoretical 32B budget unvalidated:** The 2GB accounting for Qwen2.5-32B is a theoretical projection from `codex/.../cno_edge/budget.py`, not produced or measured on actual hardware.

6. **No energy measurement:** No power sensors available. Energy/token marked NOT_RUN_NO_POWER_METER.

7. **No published baseline reproduction:** Basis Sharing, CoSpaDi, DictLLM, ProcrustesGPT results are cited from papers, not reproduced locally.
