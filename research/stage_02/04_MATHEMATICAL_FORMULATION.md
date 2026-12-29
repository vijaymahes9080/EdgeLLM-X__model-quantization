# 04 — Mathematical Formulation

## 1. Multi-Objective Pareto Optimization Problem
Given a pretrained model $M$ with $L$ layers/tensor groups, a hardware capability vector $\mathbf{h} = (R_{\text{ram}}, V_{\text{vram}}, B_{\text{mem}}, C_{\text{peak}}, P_{\text{tdp}}, \mathcal{K}_{\text{isa}})$, and a configuration $\mathbf{x} = (\mathbf{b}_w, \mathbf{b}_{kv}, \mathbf{r}_p, \alpha_{\text{spec}})$ (weight bit-widths, KV bit-widths, structured pruning ratios, speculative depth), we solve:

$$\min_{\mathbf{x} \in \mathcal{X}(\mathbf{h})} \Big( -\text{Acc}(M_{\mathbf{x}}), \; -\text{Reas}(M_{\mathbf{x}}), \; \text{TTFT}(\mathbf{x}, \mathbf{h}), \; \text{TPOT}(\mathbf{x}, \mathbf{h}), \; E_{\text{tok}}(\mathbf{x}, \mathbf{h}) \Big)$$

subject to hard physical and quality constraints:
1. **Memory Capacity**: $M_{\text{weights}}(\mathbf{b}_w) + M_{\text{kv}}(\mathbf{b}_{kv}, N_{\max}) + M_{\text{act}} + M_{\text{meta}} \le \gamma \cdot R_{\text{avail}}(\mathbf{h})$ (where $\gamma \approx 0.85$ OS headroom).
2. **Reasoning Floor**: $\text{Reas}(M_{\mathbf{x}}) \ge (1 - \epsilon) \cdot \text{Reas}(M_{\text{FP16}})$.
3. **Thermal Stability**: $\bar{P}(\mathbf{x}, \mathbf{h}) \le P_{\text{tdp}}(\mathbf{h})$.

## 2. Roofline Latency Lower Bound
For autoregressive decode (batch size $B=1$), operational intensity $\text{OI} \approx 1\text{--}2\text{ FLOP/byte}$ is strictly memory-bandwidth bound:
$$\text{TPOT}_{\min} \ge \frac{M_{\text{weights}}(\mathbf{b}_w) + M_{\text{kv}}(\mathbf{b}_{kv}, N)}{B_{\text{mem}}(\mathbf{h})} + T_{\text{dequant}}(\mathcal{K}_{\text{isa}})$$

## 3. Sensitivity-Guided Bit Allocation
For each tensor group $g$ with Hessian/activation sensitivity $\Omega_g$ and parameter count $n_g$:
$$\min_{\{b_g \in \mathcal{B}(\mathcal{K}_{\text{isa}})\}} \sum_{g} \Omega_g \cdot 2^{-2 b_g} \quad \text{s.t.} \quad \sum_g n_g b_g \le B_{\text{target}}$$
