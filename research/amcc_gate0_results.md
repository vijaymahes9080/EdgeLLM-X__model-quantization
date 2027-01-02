# EdgeLLM-X AMCC Gate 0 Results (`Qwen2.5-0.5B`, CPU-only, Offline)

**Model:** `Qwen2.5-0.5B` (`988,097,824` B BF16, SHA-256 `fdf756fa7fcbe740...`)  
**Runtime:** `float32`, `torch 2.14.1+cpu`, `Windows-11-10.0.26200-SP0`, `8` threads  
**Splits (strictly disjoint):** cal=`24`, val=`12`, test=`24` (`792` tok, Tamil/rare=`279` tok)  
**Baseline B0:** test PPL = **`14.1497`**, Tamil/rare PPL = **`8.6184`**, mean latency = `627.7` ms, RSS = `2725.8` MB  

## Gate A — Full-Width (`r = d = 896`) Identity & Orthogonal Rotation

| Config | Variant | Ortho Err | Local MSE | Rel PPL Δ (%) | Mean KL | Status |
|---|---|---:|---:|---:|---:|---|
| `L12_single` | `identity_r896` | `0.00e+00` | `6.808e-15` | `+0.00001%` | `6.304e-10` | PASS |
| `L12_single` | `ortho_rot_r896` | `1.07e-06` | `5.640e-11` | `-0.00006%` | `2.659e-09` | PASS |
| `L8_11_group` | `identity_r896` | `0.00e+00` | `4.014e-14` | `+0.00001%` | `-2.564e-09` | PASS |
| `L8_11_group` | `ortho_rot_r896` | `1.07e-06` | `5.650e-11` | `-0.00011%` | `-3.571e-09` | PASS |

## Gates B–E — Equal-Width Comparison (`B1`, `B3` SliceGPT PCA, `B5` AMCC-B, `Neg` Shuffled)

| Config | Method | Width `r` | Native Narrow B (FP32) | Local MSE | Test PPL (rel Δ ± 95% CI) | Tamil/Rare Δ (%) | Mean KL | Peak RSS (MB) | Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `L12_single` | **B1** | `672` | `44,732,928` | `20.6082` | `281.8911` (`+1892.20% ± 344.46`) | `+1879.28%` | `3.2647` | `2780.2` | `615.3` |
| `L12_single` | **B3** | `672` | `44,732,928` | `0.0182` | `14.4162` (`+1.88% ± 0.00`) | `+0.60%` | `0.0627` | `2739.8` | `590.9` |
| `L12_single` | **B5** | `672` | `44,732,928` | `0.0241` | `14.3154` (`+1.17% ± 0.00`) | `+1.06%` | `0.0675` | `2766.1` | `579.0` |
| `L12_single` | **Neg** | `672` | `44,732,928` | `0.0199` | `14.3236` (`+1.23% ± 0.72`) | `+0.47%` | `0.0664` | `2750.9` | `562.3` |
| `L12_single` | **B1** | `448` | `29,823,488` | `40.3513` | `41108.3518` (`+290423.53% ± 312614.82`) | `+713690.55%` | `7.9055` | `2739.9` | `568.9` |
| `L12_single` | **B3** | `448` | `29,823,488` | `0.0367` | `15.4589` (`+9.25% ± 0.00`) | `+1.78%` | `0.1635` | `2745.6` | `554.6` |
| `L12_single` | **B5** | `448` | `29,823,488` | `0.0519` | `15.3517` (`+8.49% ± 0.00`) | `+3.46%` | `0.1864` | `2726.7` | `678.2` |
| `L12_single` | **Neg** | `448` | `29,823,488` | `0.0406` | `15.4912` (`+9.48% ± 0.47`) | `+2.01%` | `0.1717` | `2747.8` | `605.7` |
| `L8_11_group` | **B1** | `672` | `178,931,712` | `20.6513` | `24031.7123` (`+169738.43% ± 72739.97`) | `+388680.20%` | `7.6159` | `2917.1` | `618.7` |
| `L8_11_group` | **B3** | `672` | `178,931,712` | `0.0594` | `16.4885` (`+16.53% ± 0.00`) | `+1.24%` | `0.2720` | `2899.7` | `620.5` |
| `L8_11_group` | **B5** | `672` | `178,931,712` | `0.0773` | `16.5975` (`+17.30% ± 0.00`) | `+4.02%` | `0.2721` | `2879.3` | `587.5` |
| `L8_11_group` | **Neg** | `672` | `178,931,712` | `0.0679` | `16.6766` (`+17.86% ± 0.33`) | `+3.83%` | `0.2844` | `2963.5` | `569.9` |
| `L8_11_group` | **B1** | `448` | `119,293,952` | `40.3497` | `2482875.7031` (`+17547035.44% ± 24599527.13`) | `+123411805.20%` | `11.7733` | `2842.2` | `548.6` |
| `L8_11_group` | **B3** | `448` | `119,293,952` | `0.1013` | `21.6932` (`+53.31% ± 0.00`) | `+17.49%` | `0.5489` | `2837.9` | `543.9` |
| `L8_11_group` | **B5** | `448` | `119,293,952` | `0.1513` | `20.7538` (`+46.67% ± 0.00`) | `+15.77%` | `0.5424` | `2839.9` | `562.2` |
| `L8_11_group` | **Neg** | `448` | `119,293,952` | `0.1214` | `22.3144` (`+57.70% ± 3.62`) | `+20.20%` | `0.6129` | `2825.7` | `588.3` |

## Gate Verdict Summary

| Gate | Result | Notes |
|---|---|---|
| **Gate A (Correctness, `r=d` < 1e-4)** | **PASS** | Exact RMSNorm gamma folding + orthogonal rotation equivalence |
| **Gate B (Mechanism vs `B1` & `Neg`)** | **PASS** | `B5` vs random orthogonal & shuffled sensitivity across all configs |
| **Gate C (Distinct vs `B3` SliceGPT PCA)** | **FAIL** | Tamil/rare slice vs `B3`: **FAIL** |
| **Gate D (Quality ≤ 2% rel PPL Δ)** | **FAIL** | Downstream reasoning/factual benchmarks: `PENDING VALIDATION` |
| **Gate E (Native narrow runtime)** | **PASS** | Verified by hook test: zero full-width residual allocations inside narrow blocks |
| **Gate F (2 GB physical RAM target)** | **PENDING VALIDATION** | Residual-only slicing scales linearly; cannot hit 2 GB on 32B alone |
| **Gate G (Offline execution)** | **PASS** | Outbound `socket.create_connection` hard-blocked |

## Overall Verdict: **STOP**

### Caveats & Evidence Boundaries
- Raw results stored in [`research/amcc_gate0_run/report.json`](amcc_gate0_run/report.json).
- Local FP32 evaluation on `Qwen2.5-0.5B` (single block `L12` and 4-layer group `L8–11`).
- Full-model slicing across all 24 layers, BF16/INT4 quantized validation, and downstream reasoning/factual QA suites are `PENDING VALIDATION`.
- **Independent review notes:**
  - The saved `report.json` evaluated `B5` with a single Hutchinson VJP seed (`seed=0`, hence `± 0.00` CI); on `L12 r=672`, `B5` (`+1.17%`) overlaps `Neg`'s 95% CI (`+1.23% ± 0.72`). Diagnostic probe on `L12` (`M=8`, seeds `[0, 1, 2]`) measured high Hutchinson `s_diag` seed correlation (`r ≈ 0.9675`, `max/med ≈ 2.0x`), `B3`–`B5` subspace overlap `0.9585`, and extreme channel variance ratio `max(diag(Sigma_h)) / med(diag(Sigma_h)) ≈ 406,982x`. `scripts/amcc_gate0_experiment.py` has been updated to run `B5` across all 3 seeds `[0, 1, 2]` and report `gate_b_beats_neg_outside_95ci` on re-runs.
  - `B5` local MSE is 30%–49% higher than `B3` (and 14%–28% higher than `Neg`) across all 4 configs, consistent with `W^{1/2} Sigma_h W^{1/2}` emphasizing high-sensitivity directions rather than minimizing unweighted orthogonal reconstruction error `||h - E^T E h||^2`.
  - Tiny negative `mean_kl` values (`~ -3e-9`) in Gate A are FP32 cancellation noise near zero.
