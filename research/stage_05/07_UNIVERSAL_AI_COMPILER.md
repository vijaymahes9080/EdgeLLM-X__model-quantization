# 07 — Universal AI Compiler & Optimization Platform

## Platform Architecture
- **Interfaces**: CLI (`edgellmx optimize`), Python SDK (`src/`), REST/gRPC API, and Desktop/Web GUI.
- **Pipeline**: Model Import (HF/GGUF) $\rightarrow$ `HardwareProfiler` ($\mathbf{h}$) $\rightarrow$ `ModelSensitivityProfiler` ($\Omega_g$) $\rightarrow$ Kernel-Constrained `ParetoOptimizer` $\rightarrow$ Export (`GGUF`, `ExecuTorch .pte`, `MLX`, `TensorRT-LLM`) + Rollback Manifest.
- **Safety**: Reports unsupported configurations explicitly; never silently downgrades without logging.
