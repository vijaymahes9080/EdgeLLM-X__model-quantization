# 05 — Extreme Quantization Research (Domain B)

## 1. Simple English Explanation
Neural network weights are normally stored as 16-bit floating-point numbers (FP16). **Quantization** shrinks them into smaller integers (INT8, INT4, INT2, or even 1.58-bit ternary `{-1, 0, +1}`) so they fit in smaller edge RAM and move faster across memory buses. However, shrinking below 4 bits can damage rare "outlier" weights that are critical for math and reasoning.

## 2. Technical & Mathematical Foundation
- **Uniform Affine Quantization**:
  $$W_q = \text{clamp}\left(\left\lfloor \frac{W}{s} \right\rceil + z, \, 0, \, 2^b - 1\right), \quad s = \frac{\max(W) - \min(W)}{2^b - 1}$$
- **GPTQ** (`arXiv:2210.17323`): Minimizes layer-wise reconstruction error $\|WX - W_q X\|_2^2$ using inverse Hessian $H = 2XX^T$.
- **AWQ** (`arXiv:2306.00978`): Protects top ~1% salient weight channels (identified by activation magnitude) via per-channel scaling $s^* = \arg\min_s \|Q(W \cdot \text{diag}(s))(\text{diag}(s)^{-1} X) - WX\|_2$.
- **QuaRot / SpinQuant** (`arXiv:2404.00456`, `arXiv:2405.16406`): Applies orthogonal Hadamard / learned Stiefel rotations $Q$ ($Q^T Q = I$) to weights, activations, and KV cache to eliminate outliers, enabling **W4A4KV4**.
- **BitNet b1.58** (`arXiv:2402.17764`): Native ternary weights $W_q \in \{-1, 0, +1\}$ via absmean quantization, eliminating floating-point multiplications.

## 3. Quantization Pipeline Diagram
```mermaid
flowchart TD
    FP16["FP16 Weights & Activations"] --> PTQ["PTQ (No Retraining)"]
    FP16 --> QAT["QAT / Native Low-Bit"]
    PTQ --> W4["4-Bit Sweet Spot: AWQ / GPTQ / GGUF Q4_K_M / QuaRot"]
    PTQ --> Sub4["Sub-4-Bit: QuIP# / AQLM / BiLLM (2-bit)"]
    QAT --> BitNet["BitNet b1.58 (Ternary) / EfficientQAT"]
    W4 --> Fast["Real Hardware Speedup (CUDA/Metal/NEON)"]
    Sub4 --> NeedLUT["Requires LUT/Bit-Serial Kernels (T-MAC/BitBLAS) for Speedup"]
    BitNet --> BitCpp["bitnet.cpp: 2.37x-6.17x CPU Speedup"]
```

## 4. Sub-4-Bit Reality Check: Storage vs. Hardware Speedup
- **4-bit (W4A16 / Q4_K_M)**: Universally supported in `llama.cpp`, `Marlin`, `AWQ TinyChat`, `MLX`, and `TensorRT-LLM`, delivering **2.5x–4x real speedup** on edge GPUs and CPUs.
- **Sub-4-bit PTQ (2-bit AQLM, QuIP#, BiLLM)**: Reduces *storage* by ~7x–14x, but standard GPUs/NPUs lack native 2-bit/1-bit instructions. Without custom LUT or bit-serial kernels (**T-MAC** `arXiv:2407.00088`, **BitBLAS**, **LUT-GEMM**), dequantization overhead can make 2-bit **slower** than 4-bit.

## 5. Advantages & Disadvantages
- **Pros**: 3.5x–10x memory reduction; directly alleviates memory-bandwidth bottleneck during decode.
- **Cons**: Sub-4-bit PTQ degrades multi-step math/code reasoning; activation outliers require rotation (`QuaRot`/`SpinQuant`) or smoothing (`SmoothQuant`) for W8A8/W4A4.
