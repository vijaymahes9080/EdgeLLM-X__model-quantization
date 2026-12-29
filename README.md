# EDGE-LLM-X Optimization Studio

Hardware-adaptive, offline-first LLM optimization, reasoning preservation, and deployment platform.

## Quick Start
```powershell
pip install -e . --no-deps
pytest -v                # 17/17 unit, API, CLI, and security tests
edgellmx profile         # Probe local hardware capabilities
edgellmx models list     # List open-weight models (Qwen2.5/3, Llama 3, Gemma 2/3, Phi, DeepSeek-R1, BitNet)
edgellmx studio          # Launch local Studio Web UI at http://127.0.0.1:8765
```

## Repository Structure
- `src/`: Modular engines (`models/registry.py`, `hardware/`, `profiling/`, `quantization/`, `compression/`, `reasoning/`, `memory/`, `optimization/`, `studio/`).
- `tests/`: Automated `pytest` suite (`17/17` passing).
- `scripts/`: Reproducible CPU benchmark & Pareto chart scripts.
- `research/stage_01/` .. `research/stage_05/` & `research/studio/`: Complete scientific research, 196-paper database, architecture specs, and audit reports.
