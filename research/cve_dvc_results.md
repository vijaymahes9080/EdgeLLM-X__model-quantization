# EdgeLLM-X CVE/DVC Phase 0 Experimental Results (`Qwen2.5-0.5B`)

**Branch:** `feat/cve-dvc` (branched from `main` at `42a07041a9ac565ff349cad9fbbcd3363c9b0a05`)  
**Evidence Class:** `LOCAL_MEASUREMENT` unless explicitly labeled `THEORETICAL_CALCULATION` or `PUBLISHED_MEASUREMENT`.  
**Raw Report:** [`research/cve_run/report.json`](file:///D:/current%20project/quant/research/cve_run/report.json)  
**Test Suite:** `python -m pytest tests/test_cve_certificates.py -q` → `21 passed`; `python -m pytest -q` → `82 passed`.

> [!WARNING]
> **Scope & Honest Claim Boundary**
> Solving the vocabulary (`lm_head` / `embed_tokens`) bottleneck does **not** solve the 32B-within-2-GB-RAM problem. For `Qwen2.5-32B-Instruct` in BF16 (`THEORETICAL_CALCULATION`), the untied `embed_tokens + lm_head` total `3,114,270,720` B (`2.90 GiB`), while the 64 transformer layers total **`62,413,471,744` B (`58.13 GiB`)**.

---

## 1. Verdict: **REJECTED / FALSIFIED (Phase 0 Configuration)**

Under the Phase 0 configuration (`MiniBatchKMeans` clustering on unchanged `Qwen2.5-0.5B` `model.embed_tokens.weight` at ~`3.7–3.9 MB` metadata budget), CVE/DVC achieves **perfect exactness and soundness** (`100.0%` greedy match, `0` certificate violations, `0` fallbacks), **but fails the pruning, latency, and random-control falsification criteria**:

| Falsification Criterion | Result | Status |
|---|---|---|
| 1. Any certificate violation or greedy match `< 100.0%` | `0` violations, `100.0%` exact greedy match across all 8 CVDX indexes | **PASS** (soundness confirmed) |
| 2. Mean or p95 candidate fraction `> 0.50` | Best DVC (`F_DVC_Grp_K1024_G32`): mean `0.9807`, p95 `0.9808` | **FAIL (REJECT)** |
| 3. Head latency does not improve over baseline | Best DVC `615.42 ms` vs. A (RAM FP32) `22.72 ms` (`27.1×` slower); vs. B (buffered disk) `617.48 ms` (essentially tied, `0.3%` diff) | **FAIL (REJECT vs. A; negligible vs. B)** |
| 4. Peak RSS / index overhead negates savings | Only `~1.8%` reduction in logical/4 KB-aligned reads (`255.21 MB` vs `259.66 MB` for A/B) at `3.94 MB` index metadata | **FAIL (negligible I/O reduction)** |
| 5. Random clustering achieves comparable pruning | Random `SPH K=1024`: `1.0000` vs. best DVC `0.9807` (`1.93` percentage point gap, `< 10%` threshold) | **FAIL (REJECT)** |

**Plain-English Conclusion:** Exactness works, and directed-rounding certificates have zero violations. However, unnormalized `MiniBatchKMeans` + Cauchy-Schwarz / grouped / interval upper bounds at `~3.7–3.9 MB` metadata **do not meaningfully prune** the `Qwen2.5-0.5B` tied `lm_head` (`98.1%–99.9%` of vocabulary still evaluated).

---

## 2. Environment & Model Pinning (`LOCAL_MEASUREMENT`)

| Field | Value |
|---|---|
| OS / Platform | `Windows-11-10.0.26200-SP0` |
| CPU / SIMD | `AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD` (Ryzen 7 7730U), **`AVX2`** (no AVX-512 BF16) |
| Total System RAM | `16,474,509,312` B (`15.34 GiB`) |
| Python / Torch / NumPy | `Python 3.12.10`, `torch 2.14.1+cpu`, `numpy 2.5.4` |
| Checkpoint | `models/qwen2.5-0.5b/model.safetensors` |
| Checkpoint SHA-256 | `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe` |
| Weight Tensor | `model.embed_tokens.weight` (tied `lm_head`), `[151936, 896]`, `bfloat16`, `272,269,312` B (`259.66 MiB`) |
| Hidden-State Collection | `10` prompts across 5 categories (`multilingual` incl. Tamil, `rare_token`, `coding`, `reasoning`, `near_tie`) × `6` tokens = `60` held-out states (`dtype=torch.float32` CPU for generation; mean TTFT `323.4 ms`, p95 `467.6 ms`, decode `6.86 tok/s`) |
| Total Experiment Runtime | `483.7 s` (`8.1 min`) |
| Note on Cache State | All disk-read timings are **`warm_os_page_cache_buffered`** (unprivileged Windows cannot purge the OS standby file cache; cold physical NVMe latency was **not** measured). |
| Note on Process RSS | Reported process RSS (`~3,148–3,152 MB`) reflects the benchmark harness keeping the `transformers` FP32 arena, `weights_f32`, and clustering intermediates in one process; it is **not** the standalone runtime RSS of CVE. |

---

## 3. Results Table (`LOCAL_MEASUREMENT`, `ref_dtype=float32`)

| Method | K / G | Index Meta (B) | CVDX File (B) | Cand Frac (mean / p95) | Mean Bound Slack | Logical Read (MB/tok) | 4 KB Aligned Read (MB/tok) | Head Lat mean / p95 (ms) | Greedy Match (%) | Cert Violations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A. Exhaustive Ref (RAM FP32)** | — | `0` | `0` | `1.0000 / 1.0000` | `0.00` | `259.66` | `259.66` | `22.72 / 25.16` | `100.0%` | `0` |
| **B. Blockwise SSD (buffered)** | — | `0` | `272,269,312` | `1.0000 / 1.0000` | `0.00` | `259.66` | `259.66` | `617.48 / 656.58` | `100.0%` | `0` |
| **Random-Cluster (neg ctrl)** | `1024 / —` | `3,698,752` | `277,905,408` | `1.0000 / 1.0000` | `138.97` | `260.24` | `261.50` | `355.78 / 379.99` | `100.0%` | `0` |
| **E. DVC-Sph** | `1022 / —` | `3,691,528` | `278,589,440` | `0.9808 / 0.9808` | `60.82` | `255.23` | `256.17` | `663.68 / 755.17` | `100.0%` | `0` |
| **F. DVC-Grp (G=4)** | `1022 / 4` | `3,716,056` | `278,614,016` | `0.9807 / 0.9808` | `58.81` | `255.23` | `256.16` | `625.04 / 644.95` | `100.0%` | `0` |
| **F. DVC-Grp (G=8)** | `1022 / 8` | `3,748,760` | `278,646,784` | `0.9807 / 0.9808` | `57.54` | `255.22` | `256.16` | `619.39 / 657.89` | `100.0%` | `0` |
| **F. DVC-Grp (G=16)** | `1022 / 16` | `3,814,168` | `278,712,320` | `0.9807 / 0.9808` | `55.95` | `255.22` | `256.15` | `614.73 / 637.85` | `100.0%` | `0` |
| **F. DVC-Grp (G=32)** | `1022 / 32` | `3,944,984` | `278,843,392` | `0.9807 / 0.9808` | `53.97` | `255.21` | `256.15` | `615.42 / 634.18` | `100.0%` | `0` |
| **G. DVC-Int** | `511 / —` | `3,673,132` | `277,569,536` | `0.9851 / 0.9986` | `26.43` | `256.37` | `256.84` | `625.00 / 769.37` | `100.0%` | `0` |
| **H. DVC-Hyb** | `340 / 16` | `3,708,784` | `277,286,912` | `0.9986 / 0.9990` | `26.38` | `259.87` | `260.19` | `616.16 / 635.51` | `100.0%` | `0` |
| **Offline Oracle (diag)** | `1022 / —` | `0` | — | `0.3972 / 0.6139` | `0.00` | — | — | — | `100.0%` | `0` |

*(Note: `MiniBatchKMeans` with requested `K=1024` produced `1022` non-empty clusters and `K=512` produced `511` non-empty clusters after empty-cluster compaction. Method B used 20 probes; all CVDX methods used all 60 held-out hidden states.)*

---

## 4. Root-Cause Diagnostics: Why Pruning Collapsed

1. **Extreme Cluster Imbalance (Oracle Ceiling = `39.7%`):**  
   Even the diagnostic **Offline Oracle**—which magically opens *only* the single cluster containing the true argmax token `i*`—evaluates on average **`39.72%`** of the vocabulary (p95 **`61.39%`**) on the `K=1022` `MiniBatchKMeans` partition. A small number of hub clusters absorb a huge fraction of embeddings.
2. **Loose High-Dimensional Residual Bounds:**  
   Even on tighter partitions, the mean additive upper-bound slack (`U_C_safe(h) - max_{i in C} <w_i, h>`) is:
   - `Random_SPH_K1024`: `138.97`
   - `E_DVC_Sph_K1024`: `60.82`
   - `F_DVC_Grp_K1024_G32`: `53.97` (11.3% tighter than spherical, showing the directional bound *does* reduce slack monotonically with `G`: `60.82 → 58.81 → 57.54 → 55.95 → 53.97`)
   - `G_DVC_Int_K512`: `26.43` (more than `2×` tighter than spherical even at half the clusters!)
   - `H_DVC_Hyb_K340_G16`: `26.38`
   
   Because `26–61` logit units still dwarf typical top-1/top-2 gaps, branch-and-bound cannot prune nearly enough clusters to beat exhaustive evaluation.
3. **Why `Random_SPH_K1024` was faster in latency (`355.78 ms`) than `E_DVC_Sph_K1024` (`663.68 ms`):**  
   In `Random_SPH_K1024`, cluster sizes are nearly uniform (~148 rows/block), giving steady sequential read/dispatch overhead, whereas `E_DVC_Sph_K1024` suffered from giant imbalanced blocks and Python/numpy loop overhead.

---

## 5. What This Means for Future Work (Untested Hypotheses)

- **Balanced / spherical-normalized k-means** (e.g., cosine clustering or size-capped balanced partitioning, as in `FlashHead`) is mandatory before re-testing — otherwise even the oracle hits ~`40–61%`.
- **Per-dimension variance / PCA-rotated directional or interval bounds:** Notice `G_DVC_Int` cut mean bound slack from `60.82` down to `26.43` even at `K=511`. Rotating `W` and `h` into the PCA/SVD basis of `W` (or of held-out `h` covariance) before computing coordinate intervals or grouped radii could shrink slack dramatically without changing exact logits.
- **Separate cold-NVMe benchmark process** (without loading `transformers` FP32 in the same process) is needed to measure true standalone RSS and physical SSD I/O.
