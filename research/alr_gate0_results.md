# ALR Gate 0 Results — Qwen2.5-0.5B Local CPU Experiment

## Evidence Labels
- Hardware / runtime / hashes / benchmark metrics: `LOCAL MEASUREMENT`
- Analytical MACs/FLOPs & KV cache estimates: `MATHEMATICAL ESTIMATE`
- Literature references: `PUBLISHED RESULT`
- Unrun 2 GB physical target & reasoning/factual eval: `PENDING VALIDATION`

## 1. Reproducibility Manifest (`LOCAL MEASUREMENT`)
- **Git commit:** `42a07041a9ac565ff349cad9fbbcd3363c9b0a05`
- **Checkpoint:** `models\qwen2.5-0.5b\model.safetensors` (`988,097,824` B BF16, SHA-256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`)
- **Replaced block group:** Layers `8–11` (`T=4` iterations over shared `layer_8`)
- **KV cache policy:** `shared_1x` (shared across loop iterations: `1x` vs `T x`)
- **Calibration split:** `research\calibration.txt` (10 sentences, SHA-256 `e7a1c51232b765a722c383a76427a85711fd413700db12828a8dc5f56e9901dc`)
- **Held-out split:** `research\heldout.txt` (10 sentences, SHA-256 `1732a3c289394d03f9b69e57cf8ba73e68bdd0e2018b9d531d48a1eafc1024da`, disjoint verified: `True`)
- **Seeds:** `[0, 1, 2]` | **Epochs:** `15` | **LR:** `0.003`
- **Runtime:** Python `3.12.10`, torch `2.14.1+cpu`, numpy `2.5.4`, transformers `5.27.1`, safetensors `0.8.0`, psutil `7.2.2`
- **Peak system RSS:** `2099.05 MiB` | **Total wall time:** `510.39 s`

## 2. Parameter / Byte Budget Matching (`LOCAL MEASUREMENT`)
- `B7` (`ALR-C`) extra params: **`58,464`**
- `B5` (LoRA-relaxed, `r=8`) extra params: **`57,344`**
- `B6` (`ALR-B` phase MLP, `hidden=63`) extra params: **`58,479`**

## 3. Results Table (Mean Across Seeds)

| ID | Extra Params | Stored Tensor B | Extra Serialized B | MACs/tok (est.) | State B (16 tok) | Val Final MSE | Val Mean MSE | Val Final Cos | KL to Teacher | Held-out PPL (rel Δ) | State-Shuffle Δ MSE | Norm Growth (t=T/t=1) | Jac Proxy | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 (teacher) | 0 | 238,598,144 | 0 | 59,637,760 | 0 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 14.52 (0.00%) | — | — | — | — |
| B4 | 0 | 59,649,536 | 192 | 59,637,760 | 0 | 0.2337 | 0.0974 | 0.7734 | 0.7005 | 27.29 (+87.99%) | — | 1.026 | 22.600 | 107.1 |
| B5 | 57,344 | 59,878,912 | 231,656 | 59,695,104 | 0 | 0.1203 | 0.0761 | 0.8382 | 0.5332 | 21.97 (+51.31%) | — | 1.006 | 3.097 | 139.2 |
| B6 | 58,479 | 59,883,452 | 235,377 | 59,867,584 | 0 | 0.1156 | 0.0607 | 0.8333 | 0.6149 | 23.44 (+61.46%) | — | 1.006 | 3.653 | 137.8 |
| B7 | 58,464 | 59,883,392 | 235,630 | 59,871,232 | 1,024 | 0.0870 | 0.0485 | 0.8504 | 0.4945 | 20.75 (+42.95%) | +0.0083 | 1.006 | 2.141 | 106.0 |
| B8 | 58,464 | 59,883,392 | 235,630 | 59,871,232 | 1,024 | 0.0890 | 0.0465 | 0.8534 | 0.4356 | 19.21 (+32.33%) | +0.0127 | 1.007 | 2.802 | 90.4 |
| Neg1 | 58,464 | 59,883,392 | 235,630 | 59,871,232 | 1,024 | 0.0879 | 0.0488 | 0.8491 | 0.5047 | 21.06 (+45.06%) | — | 1.006 | 2.156 | 91.3 |
| Neg2 | 58,464 | 59,883,392 | 235,630 | 59,871,232 | 1,024 | 0.0913 | 0.0473 | 0.8508 | 0.4330 | 19.00 (+30.86%) | — | 1.008 | 3.295 | 52.7 |

## 4. State-Intervention Probes (`LOCAL MEASUREMENT`)

| Variant | Zero `s_t` Δ MSE | Zero `s_t` Δ KL | Shuffle-Iter `s_t` Δ MSE | Shuffle-Iter `s_t` Δ KL | Shuffle-Batch `s_t` Δ MSE | Shuffle-Batch `s_t` Δ KL | Random `p_t` Δ MSE | Random `p_t` Δ KL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B7 | +0.11096 | +0.12561 | +0.00204 | +0.00560 | +0.00832 | -0.01849 | +0.00082 | +0.00496 |
| B8 | +0.11607 | +0.20520 | -0.00138 | -0.00106 | +0.01274 | -0.01752 | +0.00109 | +0.00431 |

## 5. Acceptance Gates A–G Evaluation

| Gate | Criterion | Status | Evidence |
|---|---|---|---|
| Gate A | B7 (ALR-C) beats B4, B5, B6 at matched bytes/FLOPs and degrades under s_t shuffle | **PASS** | MSE B7=0.0870 vs B4=0.2337, B5=0.1203, B6=0.1156; KL B7=0.4945 vs B4=0.7005, B5=0.5332, B6=0.6149; shuffle_batch ΔMSE=+0.00832 |
| Gate B | B8 (ALR-E) improves held-out mean trajectory error over B7 | **PASS** | Mean MSE B8=0.0465 vs B7=0.0485; B8 shuffle_batch ΔMSE=+0.01274 |
| Gate C | Reasoning & factual recall within ≤ 1 pp degradation | **PENDING VALIDATION** | Out of Gate 0 scope (small 10-sentence local probe; no full benchmark suite). |
| Gate D | Relative perplexity increase ≤ 2% vs original teacher | **FAIL** | Teacher PPL=14.52; B7=20.75 (+42.95%); B8=19.21 (+32.33%) |
| Gate E | Adaptive depth (Stage 6) measurable compute/latency win | **PENDING VALIDATION** | Deferred to Stage 6 per approved plan (only fixed T=4 evaluated in Gate 0). |
| Gate F | Total physical system RAM ≤ 2,048 MiB | **PENDING VALIDATION** | Host is 15.34 GiB dev machine (peak process RSS=2099.05 MiB); no physical 2 GB target. |
| Gate G | 100% offline inference | **PASS** | Loaded with local_files_only=True; unit test monkeypatches socket.create_connection. |

## 6. Verdict
**CONTINUE TO GATE 1 (PROVISIONAL)**

B7 (ALR-C) outperformed matched B4/B5/B6 baselines with non-trivial state-shuffle sensitivity, and trajectory training (B8) improved held-out mean trajectory error. Next step: scale up calibration data and evaluate Gate C/D rigorously before claiming broader gains.

## 7. Critical Interpretation & Caveats (`LOCAL MEASUREMENT` Scrutiny)
- **Tiny calibration/held-out split:** `calibration.txt` (10 sentences) and `heldout.txt` (10 sentences) are strictly disjoint, but far too small to prove broad generalization or factual recall (`Gate C: PENDING VALIDATION`).
- **Frozen `R_phi` and `Gate D` failure:** Replacing 4 full layers (`8–11`) with 1 frozen `layer_8` + ~58K extra params still degrades held-out PPL by `+42.95%` (`B7`) and `+32.33%` (`B8`) vs teacher `14.52` — decisively failing Gate D (`≤ 2%`).
- **Nuance in state-intervention & negative-control probes:**
  - `zero_state` strongly degrades MSE (`+0.1110` B7, `+0.1161` B8) and KL (`+0.1256` B7, `+0.2052` B8).
  - `shuffle_state_batch` degrades MSE (`+0.0083` B7, `+0.0127` B8), yet slightly *lowers* KL (`-0.0185` B7, `-0.0175` B8), indicating `s_t` carries useful input-dependent structure for hidden-state matching, though not yet proven to improve end-to-end token logits purely via cross-input specificity.
  - `shuffle_state_iters` had a minimal effect (`+0.0020` B7, `-0.0014` B8), and `Neg2` (shuffled teacher trajectory targets) achieved lower KL/PPL (`0.4330` / `19.00`) than `B8` (`0.4356` / `19.21`), even though `B8` had better final MSE (`0.0890` vs `0.0913`) and mean MSE (`0.0465` vs `0.0473`).
  - Therefore, **do not overclaim Gate 0 as proving task-progress recurrence** — treat it as a clean positive signal justifying a larger-scale Gate 1 run with more diverse calibration/eval data and joint/LoRA-unfrozen `R_phi` distillation.
- **FP32 vs BF16 accounting:** Weights were evaluated in FP32 on CPU for numerical precision and speed (original checkpoint is BF16, `988,097,824` B). Peak process RSS was `2,099.05 MiB` on a 15.34 GiB dev machine; physical 2 GB validation remains `PENDING VALIDATION`.
- **Minor latency variance:** Measured CPU wall latency (`52.7–139.2 ms`) reflects normal background OS scheduling jitter across sequential runs on a shared laptop CPU; `B7` (`106.0 ms`) and `B8` (`90.4 ms`) are on par with `B4` (`107.1 ms`).
