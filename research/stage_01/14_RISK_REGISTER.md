# 14 — Risk Register: EDGE-LLM-X

| Risk ID | Risk Description | Likelihood | Impact | Mitigation Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **R-01** | **Silent Reasoning Collapse**: 2–3 bit quantization passes WikiText-2 PPL but fails GSM8K/MATH/HumanEval | High | Critical | Enforce math/code/multilingual evals; use 4-bit (`Q4_K_M`/`AWQ`) or step-aligned LoRA restoration (`arXiv:2501.03035`) |
| **R-02** | **Storage-Only Compression Trap**: Unstructured pruning or 2-bit PTQ yields zero real speedup on target hardware | High | High | Require target-hardware kernel verification (`Marlin`, `T-MAC`, `bitnet.cpp`, `2:4`) before adopting any method |
| **R-03** | **Mobile Thermal Throttling**: Sustained inference drops 10–50% on smartphones/glasses | High | High | Benchmark sustained multi-turn load; use DVFS tuning & CoT token compression (`TokenSkip`) |
| **R-04** | **KV-Cache OOM on Long Context**: Long CoT or RAG overflows 4–16 GB edge RAM | Medium-High | High | Combine `GQA`/`MLA` with `KIVI` (2-bit KV) or `PM-KVQ` + `SnapKV` |
| **R-05** | **Incompatible Benchmark Baselines**: Comparing burst vs. sustained or author-tuned vs. default baselines | Medium | Medium | Separate author-reported vs. independent results; standardize Roofline + J/token telemetry |
