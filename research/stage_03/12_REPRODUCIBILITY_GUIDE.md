# 12 — Reproducibility Guide

```powershell
# 1. Run unit tests
pytest -v

# 2. Run controlled CPU benchmarks & generate Pareto chart
python scripts/run_stage03_benchmarks.py
```
- **Python**: `3.12.10` | **PyTorch**: `2.14.1+cpu` | **Seed**: `42` | **Hardware**: Recorded in `02_HARDWARE_PROFILE.json`.
