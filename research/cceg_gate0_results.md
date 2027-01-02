# EdgeLLM-X — CCEG Gate 0 Results (`Qwen2.5-0.5B`, CPU-only, Training-Free)

**Branch:** `feat/cceg-gate0`  
**Evidence Class:** `LOCAL MEASUREMENT` (checkpoint integrity & metrics), `PENDING VALIDATION` (Gates 5 reasoning/factual & 7 physical 2 GB device).

## 1. Setup (`VERIFIED FACT`)
- **Checkpoint:** `models/qwen2.5-0.5b/model.safetensors` (`988,097,824` B, BF16, SHA-256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`)
- **Compute dtype:** `float32` (CPU-only, offline `local_files_only=True`, zero training)
- **Architecture:** 24 layers, `hidden_size=896`, `intermediate_size=4864`
- **Partitioning:** 16 disjoint experts/layer (304 channels/expert, exact even split), strategy `activation_contrib` from disjoint calibration split (3 prompts)
- **Stored FFN bytes (BF16):** `627,572,736` B (`627.57` MB)
- **Evaluation split:** 6 categories (coding, reasoning, multilingual_tamil, multilingual_french, rare_knowledge, abrupt_topic_switch), `255` held-out continuation tokens total
- **Segment refresh (`B9`):** every `8` continuation tokens (strictly causal)
- **Total runtime:** `279.4` s

## 2. Gate 1 — Exact Full-Expert SwiGLU Reconstruction (`LOCAL MEASUREMENT`)

| Layer | Experts | Channels | `max_abs_err` (FP32) | `rel_err` | Tolerance | Status |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 16 | 4864 | `5.960e-07` | `3.407e-07` | `1.0e-05` | PASS |
| 12 | 16 | 4864 | `6.557e-07` | `3.299e-07` | `1.0e-05` | PASS |
| 23 | 16 | 4864 | `4.768e-07` | `3.312e-07` | `1.0e-05` | PASS |

## 3. Main Results Table (`LOCAL MEASUREMENT`)

| Method | Active Frac | Stored Bytes (BF16) | Resident Bytes (BF16) | Transitions/tok | Logical Read (MB/tok) | Val PPL (rel Δ vs B0) | KL to B0 | Peak RSS (MB) | Latency (ms) | Role |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| B0 | `1.00` | `627,572,736` | `627,572,736` | `0.000` | `627.57` | `5.66` (`+0.00%`) | `0.0000` | `2928.8` | `10617` | ref |
| B3 | `0.75` | `627,572,736` | `470,679,552` | `0.000` | `470.68` | `2362.96` (`+41670.30%`) | `6.0600` | `2928.8` | `5554` | eval |
| Global-Freq | `0.75` | `627,572,736` | `470,679,552` | `0.000` | `470.68` | `22.01` (`+289.09%`) | `1.3106` | `2928.8` | `10090` | eval |
| B8 | `0.75` | `627,572,736` | `470,679,552` | `0.000` | `470.68` | `17.80` (`+214.72%`) | `1.1045` | `2928.8` | `6288` | eval |
| B9 | `0.75` | `627,572,736` | `470,679,552` | `0.110` | `474.97` | `17.96` (`+217.49%`) | `1.0402` | `2928.8` | `36913` | eval |
| B5-Oracle | `0.75` | `627,572,736` | `470,679,552` | `0.976` | `533.84` | `9.97` (`+76.30%`) | `0.5540` | `2928.8` | `25443` | diag |
| B3 | `0.50` | `627,572,736` | `313,786,368` | `0.000` | `313.79` | `370960.81` (`+6557422.62%`) | `10.9603` | `2928.8` | `5940` | eval |
| Global-Freq | `0.50` | `627,572,736` | `313,786,368` | `0.000` | `313.79` | `232.49` (`+4009.77%`) | `3.5022` | `2928.8` | `6166` | eval |
| B8 | `0.50` | `627,572,736` | `313,786,368` | `0.000` | `313.79` | `179.86` (`+3079.40%`) | `3.3233` | `2928.8` | `6288` | eval |
| B9 | `0.50` | `627,572,736` | `313,786,368` | `0.110` | `318.84` | `211.47` (`+3638.19%`) | `3.4737` | `2928.8` | `36865` | eval |
| B5-Oracle | `0.50` | `627,572,736` | `313,786,368` | `0.976` | `385.47` | `31.20` (`+451.50%`) | `1.6308` | `2928.8` | `31085` | diag |
| B3 | `0.25` | `627,572,736` | `156,893,184` | `0.000` | `156.89` | `304444.92` (`+5381612.64%`) | `11.1649` | `2928.8` | `5819` | eval |
| Global-Freq | `0.25` | `627,572,736` | `156,893,184` | `0.000` | `156.89` | `4369.25` (`+77135.74%`) | `6.7528` | `2928.8` | `6486` | eval |
| B8 | `0.25` | `627,572,736` | `156,893,184` | `0.000` | `156.89` | `4300.69` (`+75923.91%`) | `6.8184` | `2928.8` | `6343` | eval |
| B9 | `0.25` | `627,572,736` | `156,893,184` | `0.110` | `159.89` | `4989.83` (`+88105.86%`) | `6.9227` | `2928.8` | `34033` | eval |
| B5-Oracle | `0.25` | `627,572,736` | `156,893,184` | `0.976` | `196.62` | `1185.90` (`+20863.28%`) | `5.2470` | `2928.8` | `33622` | diag |

> **Note on Logical Read (MB/tok):** Calculated in canonical BF16 checkpoint bytes as `(resident_active_ffn_bytes + transition_loaded_bytes) / 1e6`. `B5-Oracle` is a **diagnostic upper bound only** and is non-deployable because it peeks at each token's own dense SwiGLU activation.

## 4. Per-Category PPL & KL at `active_fraction = 0.50` (`LOCAL MEASUREMENT`)

| Category | B0 PPL | B3 PPL (KL) | Global-Freq PPL (KL) | B8 PPL (KL) | B9 PPL (KL) | B5-Oracle PPL (KL) |
|---|---:|---:|---:|---:|---:|---:|
| coding | 1.2 | 156031.1 (11.761) | 27.5 (3.101) | 33.2 (3.248) | 34.1 (3.257) | 4.6 (1.294) |
| reasoning | 2.8 | 48798.4 (9.790) | 91.1 (3.409) | 55.7 (2.862) | 51.8 (2.916) | 6.3 (0.773) |
| multilingual_tamil | 3.3 | 7032961.0 (14.127) | 200.1 (3.613) | 66.5 (2.965) | 143.1 (3.475) | 21.0 (1.922) |
| multilingual_french | 7.4 | 482775.6 (10.714) | 2129.4 (5.047) | 3119.9 (5.351) | 2241.5 (5.346) | 244.5 (3.017) |
| rare_knowledge | 13.8 | 165645.0 (9.033) | 220.1 (2.988) | 182.7 (2.926) | 210.8 (2.977) | 41.2 (1.332) |
| abrupt_topic_switch | 85.9 | 556480.9 (9.251) | 1408.6 (2.605) | 1113.0 (2.418) | 1779.5 (2.695) | 430.6 (1.452) |

## 5. Gate 1–8 Evaluation

| Gate | Status |
|---|---|
| `Gate_1_Correctness` | PASS |
| `Gate_2_B8_vs_B3` | PASS |
| `Gate_3_B8_vs_GlobalFreq` | PASS |
| `Gate_3_B8_vs_GlobalFreq_KL` | FAIL |
| `Gate_4_Storage_Read_Reduction` | PASS (theoretical 50.0% logical read cut at f=0.50) |
| `Gate_5_Quality_PPL_2pct` | FAIL |
| `Gate_5_Reasoning_Factual_1pp` | PENDING VALIDATION |
| `Gate_6_Net_Latency_Win` | FAIL (CPU Python hook simulation; not fused sparse kernel) |
| `Gate_7_Physical_2GB_RAM` | PENDING VALIDATION |
| `Gate_8_Offline` | PASS |

## 6. Stop / Go Verdict

**STOP — Post-hoc training-free SwiGLU channel dropping fails Gate 5 (>2% PPL degradation even at B5-Oracle 75% active).**
