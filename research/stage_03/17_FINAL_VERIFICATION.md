# 17 — Final Verification & Hypothesis Audit

| Hypothesis | Status | Evidence |
| :--- | :--- | :--- |
| **H1 (Mixed Precision > Uniform INT4)** | **Supported** (on MSE) | `0.001397` vs `0.001651` (-15.4% MSE) |
| **H2 (2-bit KV Cache)** | **Partially Supported** | Verified `quantize_kv_cache` + `StreamingLLM` sinks in unit tests & `05_REASONING_RESULTS.csv` |
| **H3 (TokenSkip + PAL)** | **Partially Supported** | Verified deterministic `PAL` AST eval (100%) & `TokenSkip` budgeter |
| **H4 (EAGLE-2 / LayerSkip)** | **NOT EXPERIMENTALLY VERIFIED** | Requires GPU/full-scale LLM checkpoint |
| **H5 (bitnet.cpp / T-MAC on RPi 5)** | **NOT EXPERIMENTALLY VERIFIED** | RPi 5 hardware not attached |

**All 17 Stage 03 deliverables, `src/` modules, `tests/` (5/5 passed), and `pareto_frontier.png` are verified.**
