# 16 — Research Presentation Outline

1. **Motivation**: Edge LLM constraints (Laptop, Mobile, Watch, Pi, Meta-class, Jetson).
2. **Stage 01 Insights**: 196 papers; 4-bit sweet spot vs. sub-4-bit kernel gap; reasoning collapse.
3. **Stage 02 Architecture**: Candidate B (Revised) — 9-engine adaptive framework.
4. **Stage 03 Implementation & Results**: `pytest` 5/5, `Adaptive_Mixed_INT4_INT8` (-15.4% MSE), `SVD` (-18.2% P50 latency).
5. **Pareto Frontier & Future Work**: `llama.cpp`/`T-MAC` kernel integration and Jetson/Mobile validation.
