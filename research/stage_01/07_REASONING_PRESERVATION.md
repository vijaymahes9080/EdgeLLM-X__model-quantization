# 07 — Reasoning Preservation Research (Domain D)

## 1. Simple English Explanation
A compressed model can still score well on basic text prediction (perplexity) while completely failing at multi-step math, coding, or non-English reasoning—because one small rounding error early in a chain of thought causes the rest of the solution to derail. Preserving reasoning requires protecting sensitive layers/KV channels, shortening redundant thinking steps, or pairing the small edge model with tools (like Python) and verifiers.

## 2. Technical & Mathematical Foundation
- **Step-Aligned Error Attribution** (`arXiv:2501.03035`): Identifies the earliest divergence step between FP16 and 4-bit quantized reasoning traces, restoring token-level margins with 300–500 curated examples via LoRA in 3–5 minutes.
- **Progressive Mixed-Precision KV Quantization (PM-KVQ)** (`arXiv:2505.21206`): Varies KV bit-width dynamically across decoding depths and sensitive Transformer blocks with RoPE-aware calibration.
- **Step-Entropy CoT Compression** (`arXiv:2508.03346`, `TokenSkip` `arXiv:2502.12067`): Measures Shannon entropy of intermediate reasoning steps to skip up to 40–80% of redundant CoT tokens with <0.4% GSM8K drop.

## 3. Intrinsic Reasoning vs. System-Level Task Performance
> [!IMPORTANT]
> External retrieval (RAG) and tool-use (Python/SymPy) improve **system-level task performance**, but they **do not restore lost parametric knowledge or intrinsic model reasoning**.

| Technique | Improves Intrinsic Reasoning? | Improves System-Level Performance? | Edge Mechanism |
| :--- | :--- | :--- | :--- |
| **Step-Aligned LoRA Restoration** (`arXiv:2501.03035`) | **Yes** (restores 4-bit math) | Yes | 300–500 traces, 3–5 min GPU |
| **PM-KVQ / MixKVQ** | **Yes** (prevents long-CoT drift) | Yes | Mixed-precision KV cache |
| **TokenSkip / Step-Entropy** | Preserves intrinsic reasoning | **Yes** (40–80% fewer tokens) | Cuts edge latency & KV memory |
| **PAL / ToRA** (`arXiv:2211.10435`, `2309.17452`) | No | **Yes** (eliminates arithmetic errors) | Offloads math to local Python |
| **Cascade Routing / Tandem** (`arXiv:2410.10347`, `2604.23623`) | No | **Yes** (~40% compute savings) | Edge SLM + Cloud LLM escalation |
| **Search-R1 / Local RAG** (`arXiv:2503.09516`) | Improves search policy | **Yes** | Compensates for pruned facts |

## 4. Multilingual & Code Sensitivity
- **Multilingual** (`arXiv:2407.03211`): Automated Japanese benchmarks showed only a 1.7% drop under PTQ, but **human evaluation revealed a 16.0% drop**, with math reasoning and non-Latin scripts degrading fastest. However, GGUF k-quantization with English importance matrices remains robust across major languages (`arXiv:2503.03592`).
- **Code** (HumanEval+): 4-bit PTQ retains pass@1 well (~70% memory savings), while 2–3 bit PTQ degrades sharply without code-specific calibration.
