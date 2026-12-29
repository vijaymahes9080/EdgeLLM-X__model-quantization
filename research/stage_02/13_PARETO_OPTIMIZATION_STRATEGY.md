# 13 — Multi-Objective Pareto Optimization Strategy

## 1. Avoiding Arbitrary Scalar Collapse
We do **not** collapse Accuracy, Reasoning, TTFT, TPOT, RAM, Energy (J/token), and Thermal Stability into an arbitrary weighted sum. Instead, we maintain an explicit **Pareto Frontier** $\mathcal{P}^*$ subject to hard constraints:
- $M_{\text{total}} \le 0.85 \cdot R_{\text{avail}}$
- $\text{Reas}(M_{\mathbf{x}}) \ge 0.95 \cdot \text{Reas}(M_{\text{FP16}})$
- $\bar{P}(\mathbf{x}) \le P_{\text{tdp}}$

## 2. Search Algorithm: Sensitivity-Guided Multi-Fidelity Search
1. **Stage 1 (Analytical Filter, <1s)**: Prune infeasible bit-widths/models via the Physical Feasibility Model.
2. **Stage 2 (Low-Fidelity Proxy, ~1 min)**: Evaluate WikiText-2 PPL + 50-sample GSM8K subset using Hessian/activation sensitivity.
3. **Stage 3 (High-Fidelity Pareto Refinement)**: Run Bayesian / Evolutionary search over remaining candidates with sustained-load hardware telemetry.
