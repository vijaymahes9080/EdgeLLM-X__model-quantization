# 06 — Model Intelligence Engine

## 1. Purpose
Evaluates layer-wise and tensor-wise sensitivity before compression so critical reasoning, attention, and outlier channels are protected.

## 2. Profiling Signals
1. **Activation Outlier Ratio**: $\max(|X_j|) / \text{mean}(|X_j|)$ per channel (`AWQ`, `SmoothQuant`, `OWL`).
2. **Hessian / Fisher Sensitivity**: Diagonal Fisher / inverse Hessian $s_i = w_i^2 / [H^{-1}]_{ii}$ (`GPTQ`, `BiLLM`, `SqueezeLLM`).
3. **Layer Redundancy (Block Influence)**: $\text{BI}_i = 1 - \mathbb{E}[\cos(X_i, X_{i+1})]$ (`ShortGPT`, `Gromov et al.`).
4. **Reasoning Sensitivity**: Step-aligned divergence between FP16 and quantized traces on GSM8K/MATH (`arXiv:2501.03035`).

## 3. Tensor Group Differentiation
- **Embeddings & LM Head**: High sensitivity; retain **INT8 / FP16**.
- **Attention `q_proj`, `k_proj`, `o_proj`**: Moderate-to-high reasoning sensitivity; protect at **INT4–INT8** (or `Q5_K_M`/`Q6_K`).
- **FFN (`gate_proj`, `up_proj`, `down_proj`)**: Bulk of parameters (~67%); most tolerant to **INT4 / INT3 / 1.58-bit** (`down_proj` has highest outlier sensitivity).
- **RMSNorm / LayerNorm**: Negligible size (<0.1%); always keep **FP16/FP32**.
