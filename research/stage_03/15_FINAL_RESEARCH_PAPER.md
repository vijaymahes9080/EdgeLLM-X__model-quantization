# 15 — EDGE-LLM-X: Hardware-Adaptive Mixed-Precision and Reasoning-Preserving Edge LLM Inference

## Abstract
Deploying Large Language Models (LLMs) on resource-constrained edge hardware requires balancing memory capacity, decode latency, and multi-step reasoning accuracy. We present **EDGE-LLM-X**, a modular optimization framework synthesized from 196 primary papers (Stage 01) and an independently reviewed architecture (Stage 02). On a 16-core CPU-only laptop (`16.47 GB` RAM, `torch 2.14.1+cpu`), our controlled experiments demonstrate that sensitivity-guided mixed precision (`Adaptive_Mixed_INT4_INT8`) reduces output MSE by **15.4%** compared to uniform INT4 (`0.001397` vs. `0.001651`) at `7.881 MB`, while 50% SVD low-rank decomposition reduces P50 latency by **18.2%** (`17.193 ms` vs. `21.016 ms`).

## 1. Introduction & Problem Statement
Autoregressive LLM decode is memory-bandwidth bound, yet aggressive uniform <4-bit quantization degrades mathematical and multilingual reasoning.

## 2. Methodology & Architecture
EDGE-LLM-X integrates: (1) `HardwareProfiler`, (2) `ModelSensitivityProfiler`, (3) `AdaptivePrecisionAllocator`, (4) `SVDCompressor`, (5) `ReasoningPreserver` (`PAL` + `TokenSkip`), (6) `KVCacheManager` (`KIVI` 2-bit + `StreamingLLM` sinks), and (7) `ParetoOptimizer`.

## 3. Experimental Setup & Results
All tests (`pytest`: 5/5 passed) and benchmarks (`seed=42`, `runs=20`) were executed on Windows 11 (`torch 2.14.1+cpu`). Full tables are in `03_BASELINE_RESULTS.csv`–`10_PARETO_FRONTIER.csv` and `pareto_frontier.png`.

## 4. Threats to Validity, Limitations & Conclusion
GPU/NPU/70B+ configurations remain **NOT EXPERIMENTALLY VERIFIED** on this CPU-only host. Within verified CPU bounds, EDGE-LLM-X confirms that sensitivity-guided mixed precision and structured/low-rank compression form complementary, nondominated Pareto trade-offs.
