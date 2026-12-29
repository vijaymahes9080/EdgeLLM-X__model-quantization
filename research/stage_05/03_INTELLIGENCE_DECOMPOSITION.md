# 03 — Intelligence Decomposition

| Capability | Requires Neural Params? | Compact / Algorithmic Alternative | Edge Strategy |
| :--- | :--- | :--- | :--- |
| **Language & Intent** | Yes (core) | 135M–1.5B SLM (`SmolLM2`, `Qwen2.5`) | Quantized neural backbone |
| **Factual Knowledge** | No (externalizable) | Local vector/BM25 RAG index on flash | Externalize to storage |
| **Arithmetic / Symbolic Math** | No (brittle in SLMs) | `PAL` local Python / SymPy | Algorithmic offloading |
| **Verification** | Hybrid | Deterministic unit/AST/type checks | Offline verifier |
| **Context Management** | Hybrid | `StreamingLLM` sinks + `SnapKV` | Bounded $O(1)$ KV cache |
