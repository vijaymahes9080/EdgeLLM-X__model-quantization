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
pytest -v                # 29/29 unit, API, security, and experiment tests
edgellmx profile         # Probe local hardware capabilities
edgellmx models list     # List 39 open-weight models (Qwen2.5/3, Llama 3, Gemma 2/3, Phi, DeepSeek-R1, BitNet)
edgellmx studio          # Launch local Studio Web UI at http://127.0.0.1:8765
```

## Repository Structure
- `src/`: Modular engines (`models/registry.py`, `policy/feasibility.py`, `memory/kv_manager.py`, `knowledge/fts5_store.py`, `reasoning/preserver.py`, `profiling/`, `quantization/`, `compression/`, `optimization/`, `studio/`).
- `tests/`: Automated `pytest` suite (`29/29` passing).
- `scripts/`: Reproducible CPU benchmark, 5-experiment harness (`run_5_experiments_harness.py`), and paper downloaders.
- `research/`: Stages 01–05, Studio consolidation, 71-source NotebookLM catalog, and `EXPERIMENT_TRACKER.csv`.
