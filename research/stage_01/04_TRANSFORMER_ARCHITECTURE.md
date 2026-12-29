# 04 — Model & Transformer Architecture Research (Domain A)

## 1. Simple English Explanation
A Transformer LLM predicts the next word by looking back at all previous words ("attention"). In standard **Multi-Head Attention (MHA)**, every word stores a Key and Value memory vector for every attention head, which grows huge on long conversations. Newer architectures shrink this memory by sharing Keys/Values across heads (**MQA/GQA**), compressing them into a tiny summary (**MLA**), or replacing attention with a fixed-size rolling memory (**Mamba/RWKV**).

## 2. Technical & Mathematical Foundation
- **Scaled Dot-Product Attention**:
  $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
- **KV-Cache Memory Scaling**: For $L$ layers, $H_{kv}$ KV heads, head dim $d_h$, sequence length $N$, and bytes-per-element $b$:
  $$\text{KV}_{\text{bytes}} = 2 \cdot L \cdot H_{kv} \cdot d_h \cdot N \cdot b$$
- **Grouped-Query Attention (GQA)** (`arXiv:2305.13245`): Partitions $H_q$ query heads into $G$ groups sharing $G$ KV heads, reducing KV cache by $H_q / G$.
- **Multi-head Latent Attention (MLA)** (`arXiv:2405.04434`): Projects hidden state $h_t$ into a low-rank latent vector $c_t^{KV} = W^{DKV} h_t$, cutting KV cache by **93.3%** in DeepSeek-V2.
- **State Space Models (Mamba / Mamba-2)** (`arXiv:2312.00752`, `arXiv:2405.21060`): Discretized recurrence $h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t$, yielding **$O(1)$ inference memory** and linear $O(N)$ prefill.

## 3. Architecture Comparison Diagram
```mermaid
flowchart LR
    H["Hidden State h_t"] --> MHA["MHA: H_kv = H_q (100% KV)"]
    H --> GQA["GQA: H_kv = G (12.5%-25% KV)"]
    H --> MLA["MLA: Low-rank c_t^KV (~6.7% KV)"]
    H --> SSM["Mamba-2 / RWKV: O(1) Recurrent State (0% KV)"]
```

## 4. Practical Example & Modification Taxonomy
| Technique | Modification Type | Retraining Required? | Edge Benefit |
| :--- | :--- | :--- | :--- |
| **FlashAttention-2/3** | Kernel-only | No (Inference-time) | $O(N)$ SRAM-tiled attention; 2x–4x prefill speedup |
| **StreamingLLM (Attention Sinks)** | KV-cache eviction | No (Inference-time) | Constant $O(1)$ KV cache for infinite streaming |
| **GQA** (`arXiv:2305.13245`) | Architectural | Yes (~5% uptraining or pretrain) | 4x–8x KV cache & bandwidth reduction |
| **MLA / Mamba-2 / RWKV-6 / Zamba** | Architectural | Yes (Pretrain from scratch) | Minimal/zero KV cache; ideal for edge if trained at 1B–7B |
| **Mixture-of-Experts (Mixtral/DeepSeekMoE)** | Architectural | Yes (Pretrain / Upcycle) | Lower FLOPs/token, but **high total RAM** for all experts |

## 5. Advantages & Disadvantages
- **GQA / MLA**: Preserves Transformer recall and in-context learning while slashing KV-cache traffic.
- **Mamba-2 / RWKV**: Eliminates KV-cache growth entirely ($O(1)$), but pure SSMs lag Transformers on exact in-context copying; **Hybrid Transformer-SSM** (`Jamba`, `Zamba`) bridges this gap.
- **MoE on Edge**: Reduces compute per token, but storing 47B+ total parameters exceeds 8–16 GB edge RAM unless paired with CPU/flash offloading (`PowerInfer-2`, `KTransformers`).
