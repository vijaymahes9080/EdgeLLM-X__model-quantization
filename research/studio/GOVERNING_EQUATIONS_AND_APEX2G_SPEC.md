# EDGE-LLM-X — Governing Equations, 2,048 MB `APEX-2G` Budget & Cluster A Spec

## 1. Core Edge Memory & Roofline Equations
- **Total Resident Memory**:
  $$M_{\text{total}} = M_{\text{weights}} + M_{\text{KV}} + M_{\text{buffer}}, \quad M_{\text{weights}} = \frac{P \times b}{8}$$
  - *Worked Example (Llama 3.2 3B @ `Q4_K_M`, $4.9\text{ bpw}$)*: $\frac{3.21 \times 10^9 \times 4.9}{8} \approx 1.966\text{ GB}$ weights alone.
- **Standard Dynamic KV Cache**:
  $$M_{\text{KV}} = 2 \times L \times H_{\text{kv}} \times d_{\text{head}} \times C \times B_{\text{val}}$$
  - *Worked Example (Llama 3.2 3B, $L=28, H_{\text{kv}}=8, d_{\text{head}}=128, \text{FP16}$)*: $114.7\text{ KB/token}$ ($\approx 0.47\text{ GB}$ @ 4K; $\approx 15.03\text{ GB}$ @ 128K).
- **Memory-Bandwidth Roofline Ceiling**:
  $$S_{\max} \approx \frac{BW_{\text{usable}}}{M_{\text{weights}} + M_{\text{KV\_active}}}$$
  - *Jetson Orin Nano Super* ($102\text{ GB/s} \times 0.70$, 2.0 GB 3B): $\approx 35.7\text{ tok/s}$.
  - *2 GB Cortex-A55* ($6.2\text{ GB/s}$, 215 MB `APEX-2G Core`): $r=1 \implies 34.7\text{ ms/tok}$ ($\approx 28.8\text{ tok/s}$); $r=8$ uncached DRAM $\implies \approx 3.6\text{ tok/s}$.

## 2. KV-Cache Quantization (`KIVI`, `K4V2`, `PM-KVQ`)
- **KIVI Effective Bits** ($G=64, R=128$): `KIVI-2` = $2.50$ eff. bits ($6.40\times$ vs. FP16; $2.55$ bits / $6.27\times$ @ 32K); `KIVI-4` = $4.50$ eff. bits ($3.56\times$).
- **Asymmetric `K4V2`**: $b_K=4$ ($4.50$ eff. bits) + $b_V=2$ ($2.50$ eff. bits) = $3.50$ avg eff. bits (**75.2%** vs. `K2V4` **54.7%**).
- **PM-KVQ Equivalent Right Shift**: $X_b = ((2^{2b} - 2^b + 1)(X_{2b} + 2^{b-1})) \gg 3b$.
- **32K Context KV Comparison**: `Qwen3-0.6B` FP16 (`3,584 MB`) $\rightarrow$ `Qwen3-0.6B` 2-bit (`528.6 MB`) $\rightarrow$ `APEX-2G` `K=V` Unified 2-bit + GDN (`26.2 MB`).

## 3. Hidden Embedding Tax (Per-Table Footprint)
- `BitNet b1.58 2B4T` ($V=128,256, d=2,560$): `626.2 MB` FP16 / `175.4 MB` Q4.
- `Qwen3.5-0.8B` ($V=248,320, d=1,024$): `485.0 MB` FP16 / `135.8 MB` Q4.
- `Gemma 4 E2B` ($V=262,144, d=1,536$): `768.0 MB` FP16 / `215.0 MB` Q4.
- `Compact Reasoning BBPE` ($V=32,768 / 65,536, d=1,024$): `64.0 / 128.0 MB` FP16 / **`17.9 / 35.8 MB` Q4**.

## 4. Complete 2,048 MB `APEX-2G Core` Budget
- OS/Kernel/UI: `850 MB` (41.5%) | Core Weights (0.9B `W1.58A8`, 2P+6R+2C): `215 MB` (10.5%) | Compact Vocab + PLE: `65 MB` (3.2%) | KV Cache (32K, 6L Attn + GDN): `21 MB` (1.0%) | Activation & T-MAC LUT: `45 MB` (2.2%) | SQLite FTS5 + 1-bit `sqlite-vec`: `40 MB` (2.0%) | Sandboxed Tool Engine (MicroPython + CAS): `35 MB` (1.7%) | Flash PKM Buffer (4K-aligned): `16 MB` (0.8%) | Safety Headroom: `761 MB` (37.2%) $\rightarrow$ **Total: 2,048 MB (100.0%)**.

## 5. Cluster A (Architecture & Hybrid SSM/Attention)
- **Breakthroughs**: 3:1 Gated DeltaNet + Unified `K=V` Attention, `2P/6R/2C` Recurrent-Depth (`arXiv:2502.05171`), `PLDTree` (1.40–1.69× on 1B–2B SLMs), `EAGLE-2` (1.44–1.81×), `CAST` (up to 5.2×), `Mirror-SD`.
- **Key Failure Modes**: Independent drafters fail on 1B–2B SLMs (8.3–9.4 ms/step $\rightarrow$ 0.55–0.96× slowdown); recurrent DRAM thrashing without L2/L3 residency or self-speculative batching; joint pretraining of `APEX-2G` remains unverified.
