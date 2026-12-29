# 07 — Reasoning Degradation Analysis

- **Evidence**: Uniform <4-bit quantization degrades GSM8K/MATH by up to 70% (`arXiv:2501.03035`), and human-evaluated non-English reasoning by 16% (`arXiv:2407.03211`).
- **Audit Finding**: Our Stage 03 `Adaptive_Mixed_INT4_INT8` reduced layer output MSE by **15.4%**, but **intrinsic GSM8K/MATH reasoning retention on a real 1B–7B LLM remains NOT EXPERIMENTALLY VERIFIED** on this host.
