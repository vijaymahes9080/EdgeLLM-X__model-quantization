# 01 — Independent Workspace Audit (Phase 1)

## 1. Ground-Truth Inventory
- **`research/stage_01/`**: 17 files (196 deduplicated papers in `11_RESEARCH_PAPER_DATABASE.csv`, 196 BibTeX entries in `16_REFERENCES.bib`).
- **`research/stage_02/`**: 20 files (ADRs, 3 candidate architectures, 9 engine specs, feasibility & independent review).
- **`research/stage_03/`**: 18 files (17 deliverables + `pareto_frontier.png`).
- **`src/`**: 7 implemented Python modules (`hardware`, `profiling`, `quantization`, `compression`, `reasoning`, `memory`, `optimization`).
- **`tests/test_edgellmx.py`**: 5 unit tests — **5/5 passing** (`pytest -q`, 5.01s).

## 2. Adversarial Classification
- **Verified and implemented**: `probe_hardware`, `compute_tensor_sensitivity`, `quantize_tensor_symmetric`, `allocate_mixed_precision`, `svd_compress_linear`, `safe_eval_arithmetic`, `compress_cot_tokens`, `quantize_kv_cache`, `apply_attention_sinks`, `pareto_frontier`.
- **Implemented but unverified on real 7B+ LLMs**: All modules above were tested on a 4-layer synthetic Transformer (`50.4 MB` FP32), not on 7B–70B open-weight checkpoints.
- **Research only / Missing in code**: `EAGLE-2`, `LayerSkip`, `BitNet b1.58` / `bitnet.cpp`, `T-MAC`, `Marlin`, `PowerInfer-2`, `Step-Aligned LoRA` training loop.
