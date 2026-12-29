# 09 — Structural Compression Engine

## 1. Retraining vs. Training-Free Branches
- **Training-Free (Inference/PTQ)**: `ShortGPT` (layer pruning), `SliceGPT` (row/col deletion), `SVD-LLM` (whitened low-rank), `Wanda` (unstructured/2:4).
- **Requires Recovery / Retraining**: `LLM-Pruner` + LoRA, `Gromov et al.` (40–50% layer pruning + QLoRA healing), `Sheared LLaMA`, `MiniLLM` (reverse-KLD distillation), `BitNet b1.58` (pretrain from scratch).

## 2. Hardware-Supported Sparsity Rule
- **Unstructured 50% Sparsity**: **Disabled** on GPUs/NPUs (storage-only); enabled **only** if targeting `DeepSparse` on x86 CPU.
- **2:4 N:M Sparsity**: Enabled **only** on NVIDIA Ampere+ (e.g., Jetson Orin, RTX 30/40) with `cuSPARSELt` / `TensorRT-LLM`.
- **Structured Dense Reduction** (`LLM-Pruner`, `ShortGPT`, `SVD-LLM`): Universally accelerates **all** edge CPUs, GPUs, and NPUs.
