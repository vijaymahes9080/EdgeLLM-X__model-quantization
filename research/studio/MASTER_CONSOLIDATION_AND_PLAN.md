# EDGE-LLM-X Optimization Studio — Consolidated Decision Report & Milestone 0–12 Plan

## 1. Verified Ground Truth (Stages 01–05)
- **Literature**: 196 unique verified papers (`research/stage_01/`).
- **Architecture**: Candidate B (9-engine modular architecture, `research/stage_02/`).
- **Code & Tests**: `src/` (7 modules), `tests/test_edgellmx.py` (**5/5 passing** via `pytest -q`).
- **Measured CPU Baseline** (`torch 2.14.1+cpu`, `16.47 GB` RAM, `8.23 GB` free):
  - `Dynamic_INT8`: `12.61 MB`, `P50 = 20.281 ms`, `MSE = 0.000108`.
  - `Adaptive_Mixed_INT4_INT8`: `7.881 MB`, `MSE = 0.001397` (**-15.4% MSE** vs. `Uniform_INT4_Sim` `0.001651`).
  - `SVD_LowRank_50pct`: `P50 = 17.193 ms` (-18.2% latency), high MSE (`0.07541`) without healing.
- **Unverified / Missing**: Real 1B–7B GSM8K/HumanEval+, `llama-cpp-python` packed INT4 kernels, `EAGLE-2`/`LayerSkip`, GPU/NPU/`J/token`, `pyproject.toml`.

## 2. Algorithm Taxonomy Mapping
| Working Name | Mapped Stage 02/03 Engine | Status |
| :--- | :--- | :--- |
| **RAMP-X** | `ModelSensitivityProfiler` + `AdaptivePrecisionAllocator` | Implemented (simulated INT4/INT8); needs `Qwen2.5-1.5B` validation |
| **HAQO-X** | `HardwareProfiler` + `KernelRouter` | `HardwareProfiler` implemented; `llama.cpp` adapter pending |
| **AKVM-X** | `KVCacheManager` (`KIVI` 2-bit + `StreamingLLM` sinks) | Implemented & unit-tested |
| **QRE-X** | `ReasoningPreserver` (`PAL` + `TokenSkip` + Step-LoRA) | `PAL` & `TokenSkip` implemented; Step-LoRA pending |
| **DCE-X** | `AdaptiveExecutionEngine` (`LayerSkip` / `EAGLE-2`) | Research-only |
| **HME-X** | `MemoryManagementEngine` (`mmap` / `PowerInfer-2`) | Research-only |
| **NIP-X** | `StructuralCompressor` + `Distillation` | `SVDCompressor` implemented; distillation research-only |
| **POC-X** | `ParetoOptimizer` | Implemented & unit-tested |

## 3. Quality-Preservation Policies (MODE A–H)
- **MODE A (Strict Lossless)**: Bit-exact (`FP16`/`BF16`/`ZipNN`/`DFloat11`).
- **MODE B (Quality Preserving)**: $\ge 98\%$ reasoning retention (`Q5_K_M`/`Q4_K_M` + `RAMP-X`).
- **MODE C (Quality First)**: $\ge 95\%$ reasoning retention (`Q4_K_M` + `QRE-X` Step-LoRA).
- **MODE D (Balanced)**: Pareto-optimal (`Q4_K_M` + `AKVM-X` 2-bit KV).
- **MODE E–H (Max Speed / Min Memory / Min Energy / Extreme Edge)**: Explicit degradation warnings + infeasibility gate.

## 4. Milestone 0–12 Implementation Roadmap
- **M0**: Workspace audit & `pyproject.toml` dependency baseline.
- **M1**: Reproducible baseline inference (`llama-cpp-python` + `Qwen2.5-1.5B-Instruct`).
- **M2–M3**: Hardware/Model intelligence & Physical Feasibility Engine.
- **M4–M5**: `POC-X` Pareto planner & `RAMP-X` / `HAQO-X` quantization pipeline.
- **M6–M7**: `QRE-X` reasoning validation & `AKVM-X` KV-cache optimization.
- **M8–M9**: Runtime adapters, deployment packager, & FastAPI/Web Optimization Studio UI.
- **M10–M12**: Cross-hardware validation, Commercial MVP, & Smartwatch/Extreme-Edge research.
