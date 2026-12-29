# 06 — Model Compression Research (Domain C)

## 1. Simple English Explanation
While quantization shrinks *how many bits* each number uses, **Model Compression** removes redundant parts of the neural network itself (pruning weights, channels, or entire layers), factors large matrices into smaller ones (SVD), or trains a small "student" model to mimic a large "teacher" model (distillation).

## 2. Technical & Mathematical Foundation
- **Wanda** (`arXiv:2306.11695`): One-shot pruning score $S_{ij} = |W_{ij}| \cdot \|X_j\|_2$ (no Hessian inversion or weight updates).
- **SparseGPT** (`arXiv:2301.00774`): Layer-wise Optimal Brain Surgeon (OBS) sparse regression with inverse Hessian Cholesky updates.
- **ShortGPT / Layer Pruning** (`arXiv:2403.03853`, `arXiv:2403.17887`): Removes redundant deeper layers with low Block Influence $\text{BI}_i = 1 - \mathbb{E}[\cos(X_i, X_{i+1})]$, optionally healed with QLoRA.
- **SVD-LLM** (`arXiv:2403.07378`): Truncation-aware data whitening ($S S^T = X X^T$) before SVD so singular value truncation equals exact output MSE.
- **MiniLLM** (`arXiv:2306.08543`): Reverse-KLD logit distillation $\min \text{KL}(p_{\text{student}} \| p_{\text{teacher}})$ to avoid overestimating low-probability teacher modes.

## 3. Storage Compression vs. Actual Inference Acceleration
```mermaid
flowchart LR
    P["Pruning & Compression"] --> Unstruct["Unstructured 50% (Wanda / SparseGPT)"]
    P --> NM["N:M 2:4 Sparsity"]
    P --> Struct["Structured: LLM-Pruner / ShortGPT / SVD-LLM"]
    Unstruct --> StorageOnly["Storage Compression Only on Dense GPUs"]
    NM --> Ampere["Up to 2x Speedup on Ampere+ Sparse Tensor Cores"]
    Struct --> Universal["Universal Dense Speedup on CPU / GPU / NPU"]
```

## 4. Practical Example
- **Unstructured 50% Wanda**: Cuts non-zero weights by 50%, but dense mobile NPUs and consumer GPUs still load/multiply zeros unless using specialized sparse engines (e.g., `DeepSparse` on CPU).
- **Structured Layer Pruning (Gromov et al., 40% depth) + QLoRA healing**: Produces a smaller, standard dense model that runs **~1.7x–2x faster** on *every* edge runtime (`llama.cpp`, `MLX`, `ExecuTorch`) and also shrinks KV cache by 40%.

## 5. Advantages & Disadvantages
- **Pros**: Structured pruning + SVD-LLM + distillation yield universal hardware speedups and smaller KV caches.
- **Cons**: Aggressive layer/channel pruning (>25–30%) degrades generative and mathematical reasoning unless healed with LoRA/QLoRA or distillation.
