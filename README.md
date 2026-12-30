# EDGE-LLM-X Optimization Studio

> Hardware-adaptive, offline-first LLM optimization, reasoning preservation, and 2 GB extreme-edge deployment platform.

<p align="center">
  <img src="image.png" alt="EDGE-LLM-X Optimization Studio Overview" width="85%" />
</p>

<p align="center">
  <img src="docs/images/apex2g_2gb_budget.png" alt="APEX-2G 2,048 MB Physical RAM Budget" width="48%" />
  <img src="research/stage_03/pareto_frontier.png" alt="CPU Pareto Frontier" width="48%" />
</p>

## Quick Start
```powershell
pip install -e . --no-deps
pytest -v                # 33/33 unit, API, security, and experiment tests
edgellmx profile         # Probe local hardware capabilities
edgellmx models list     # List 39 open-weight models (Qwen2.5/3, Llama 3, Gemma 2/3, Phi, DeepSeek-R1, BitNet)
edgellmx studio          # Launch local Studio Web UI at http://127.0.0.1:8765
```

## Repository Structure
- `src/`: Modular engines (`models/registry.py`, `policy/feasibility.py`, `memory/kv_manager.py`, `knowledge/fts5_store.py`, `reasoning/preserver.py`, `profiling/`, `quantization/`, `compression/`, `optimization/`, `studio/`).
- `tests/`: Automated `pytest` suite (`33/33` passing).
- `scripts/`: Reproducible CPU benchmark, 5-experiment harness (`run_5_experiments_harness.py`), and paper downloaders.
- `research/`: Stages 01–05, Studio consolidation, 71-source NotebookLM catalog, and `EXPERIMENT_TRACKER.csv`.

## Best Verified Architecture & Parameters
All metrics below are measured on the local CPU-only host via `python scripts/run_5_experiments_harness.py` and tracked in [EXPERIMENT_TRACKER.csv](research/studio/EXPERIMENT_TRACKER.csv):

| Experiment | Winning Variant | Primary Metric | Key Measured Parameters | Status |
| :--- | :--- | :--- | :--- | :--- |
| **EXP-1: Reasoning & Self-Repair** | `pal_1shot_self_repair` | `accuracy = 1.0000` | `repaired=3`, `latency_ms=0.154`, `rss_mb=196.47` | `MEASURED` (PASS) |
| **EXP-2: KV Cache Quantization** | `APEX2G_UNIFIED_GDN_3_1` | `mse = 0.080499` | `eff_bits=0.88`, `compression_ratio=18.29x`, `cpu_latency_ms=4.327` | `MEASURED` (PASS) |
| **EXP-3: Flash-Backed Hybrid RAG** | `sqlite_fts5_bm25_plus_semantic_rrf` | `recall_at_3 = 1.0000` | `p50_ms=1.337`, `p95_ms=1.499` | `MEASURED` (PASS) |
| **EXP-6: Flash-Backed 32B Streaming** | `FLASH_SPARSE_32B_90PCT` | `effective_tok_s = 12.06` | `latency_ms=82.898`, `peak_rss_mb=263.41`, `bytes_read_mb=17.59`, `sparsity=0.90` | `MEASURED` (PASS) |
| **EXP-4 / EXP-5: GPU RL & NPU Power** | `simpletir_grpo_rl` / `cpu_npu_differential_power` | `NOT_RUN` | `cuda_available=False`, `npu_detected=False` | `NOT_RUN_NO_GPU` / `NOT_RUN_NO_NPU` |
