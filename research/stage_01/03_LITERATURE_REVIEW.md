# 03 — Literature Review: EDGE-LLM-X

## 1. Overview of the Research Landscape
Our systematic survey of **200+ primary papers** (2017–2026) across arXiv, NeurIPS, ICML, ICLR, ACL, EMNLP, MLSys, SOSP, OSDI, ASPLOS, ISCA, and EuroSys reveals a clear structural evolution in edge LLM research:
- **Phase 1 (2017–2022)**: Foundational Transformer scaling (`arXiv:1706.03762`, `arXiv:2005.14165`), early-exit/distillation (`DistilBERT`, `TinyBERT`, `MobileBERT`), and first-generation 8-bit/4-bit PTQ (`LLM.int8()`, `ZeroQuant`, `GPTQ`).
- **Phase 2 (2023–2024)**: Hardware-aware quantization (`AWQ`, `SmoothQuant`, `QuaRot`, `SpinQuant`), sub-4-bit & native 1.58-bit (`BitNet b1.58`, `QuIP#`, `AQLM`), linear-time SSMs (`Mamba`, `Mamba-2`, `RWKV-5/6`, `Jamba`), and memory-bandwidth-aware inference (`FlashAttention-2`, `PagedAttention`, `Speculative Decoding`, `KIVI`, `PowerInfer`, `LLM in a flash`).
- **Phase 3 (2025–2026)**: Reasoning-preserving compression (`PM-KVQ`, `MixKVQ`, `Quantization Meets Reasoning`, `TokenSkip`), CPU/NPU LUT kernels (`T-MAC`, `bitnet.cpp`, `eTorch-QNN`), and real-world edge hardware characterization (`RooflineBench`, `arXiv:2603.23640` thermal throttling, `HealthSLM-Bench`, `LLM-Glasses`).

## 2. Synthesis of Evidence Quality & Contradictions
- **Author-Reported vs. Independent Benchmarks**:
  - Author-reported 2-bit/3-bit PTQ papers often report strong WikiText-2 perplexity, whereas independent evaluations on mathematical reasoning (`arXiv:2501.03035`) and human-evaluated multilingual tasks (`arXiv:2407.03211`) reveal severe degradation.
  - Burst smartphone benchmarks (1–2 iterations) overstate sustained throughput by **10%–50%** compared to thermal-equilibrium sustained loads (`arXiv:2603.23640`).
- **Storage vs. Speedup**:
  - Unstructured pruning (`Wanda`, `SparseGPT`) and codebook/vector quantization (`AQLM`, `BiLLM`) reduce storage, but **do not** accelerate inference on standard edge hardware without specialized sparse or LUT kernels (`T-MAC`, `bitnet.cpp`, `BitBLAS`).

Full structured 21-field records for all 200+ papers are maintained in [11_RESEARCH_PAPER_DATABASE.csv](file:///d:/current%20project/quant/research/stage_01/11_RESEARCH_PAPER_DATABASE.csv) and [16_REFERENCES.bib](file:///d:/current%20project/quant/research/stage_01/16_REFERENCES.bib).
