# 14 — Physical Feasibility Analysis

## 1. Exact Memory Equations
$$M_{\text{total}} = \underbrace{\frac{N_{\text{params}} \cdot b_w}{8}}_{\text{Weights}} + \underbrace{M_{\text{meta}}(g, b_w)}_{\text{Scales/Zeros}} + \underbrace{2 \cdot L \cdot H_{kv} \cdot d_h \cdot S \cdot \frac{b_{kv}}{8}}_{\text{KV Cache}} + M_{\text{act}} + M_{\text{buf}}$$
- For `Q4_K_M` (~4.5–4.85 bits/param effective): 7B $\approx 4.2\text{ GB}$, 14B $\approx 8.5\text{ GB}$, 32B $\approx 19.5\text{ GB}$, 70B $\approx 42\text{ GB}$.

## 2. Feasibility Matrix (7B, 14B, 32B, 70B+ across 2, 4, 8, 16 GB)
| Model | 2 GB (Watch/Low Mobile) | 4 GB (RPi/Budget Phone) | 8 GB (Laptop/Mobile) | 16 GB (Laptop/Jetson) |
| :--- | :--- | :--- | :--- | :--- |
| **7B** | **Impossible** (resident) | **Theoretically Feasible** (2-bit `QuIP#`/storage-only; slow) | **Practically Usable** (`Q4_K_M`, tight KV) | **Practically Usable** (`Q4_K_M` + long KV + `EAGLE-2`) |
| **14B** | **Impossible** | **Impossible** (resident) | **Theoretically Feasible** (2-bit/flash-backed) | **Practically Usable** (`Q4_K_M` ~8.5 GB + 2-bit KV) |
| **32B** | **Impossible** | **Impossible** | **Impossible** (resident) | **Experimentally Feasible** (`IQ2_XXS`/flash-backed) |
| **70B+** | **Impossible** | **Impossible** | **Impossible** | **Storage/Hybrid Only** (`AirLLM`/`PowerInfer` — not interactive) |
