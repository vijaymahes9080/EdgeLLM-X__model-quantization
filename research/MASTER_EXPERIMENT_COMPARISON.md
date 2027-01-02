# EdgeLLM-X — Master Experiment Comparison Table

> **Purpose:** Single living scoreboard comparing **every** EdgeLLM-X research track side-by-side so you can instantly see what won, what failed, what is promising, and what remains unresolved for the long-term target (**32B-class capability in ≤ 2 GB total physical RAM, offline**).  
> **Update rule:** Update this file after **every** completed step/experiment. Never fabricate numbers or mix `SIMULATION` with `REAL_MODEL`.

**Last Updated:** `2027-01-02` | **Dev Host:** Windows 11, Ryzen 7 7730U (8C/16T, AVX2), `15.34 GiB` RAM, CPU-only (no GPU/NPU)  
**Target Reference (`Qwen2.5-32B-Instruct`, BF16):** `65,527,752,704` B (`61.03 GiB`) total = `58.13 GiB` (64 layers) + `2.90 GiB` (untied `embed_tokens + lm_head`).

---

## 1. At-a-Glance Leaderboard (Which Is Best?)

| Rank / Tier | Track | Verdict | Best For | Why (1-line summary) |
|---|---|---|---|---|
| **🥇 Keep (Support)** | **EXP-1 (PAL 1-shot)** | **PASS** (component) | Exact math/code tools | `6/6` exact (`1.0000`) with 1-shot self-repair, `0.094 ms`, `196.55 MB` RSS |
| **🥇 Keep (Support)** | **EXP-2 (`APEX2G_UNIFIED_GDN_3_1`)** | **PASS** (component) | KV-cache compression | `18.29×` compression (`0.88 eff_bits`), MSE `0.080499`, `0.966 ms` |
| **🥇 Keep (Support)** | **EXP-3 (SQLite FTS5 + RRF)** | **PASS** (component) | External factual memory | `1.0000` recall@3 (`8/8`), `p50=0.399 ms`, `p95=0.463 ms` — compensates for lost parametric recall |
| **🥈 Most Promising (Research)** | **ALR Gate 0 (`ALR-C` / `ALR-E`)** | **CONTINUE → GATE 1** | Compressing layer depth | `B7` beat matched `B4`/`B5`/`B6` on MSE & KL; `B8` cut PPL `+87.99%` → **`+32.33%`** (needs larger corpus + unfrozen `R_phi`) |
| **🟡 Hold (Needs High-Sens Layer)** | **FSST Gate 0 (`Selective SSM`)** | **HOLD / REVIEW** | Cutting KV cache at long ctx | `3.66×` smaller state than KV@256 (`T*=70`), `B6_disc` PPL `-0.96%`, **but** layer `12` too insensitive (Gate A & D fail) |
| **🟡 Mixed / Unmatched** | **EXP-6 (`FLASH_SPARSE` / `HOT_CACHE`)** | **PARTIAL** (synthetic) | SSD FFN streaming | `90PCT`: `16.31 tok/s`, `17.59 MB/tok`. `HOT_CACHE`: cuts bytes/tok **36%** (`11.18 MB`), **but** slower (`7.43 tok/s`) due to Python overhead |
| **🟡 Synthetic Only** | **CNO-E** | **SYNTHETIC PASS** | Shared operator dictionary | Beat `shared_diagonal` on synthetic test; `real_model: NOT_RUN` |
| **🔴 Reject / Stop** | **NPC Pro-Max** | **REJECT (current menu)** | Structured weight compilation | `0/126` runs beat SVD (summary `3/42` pairs); `lowrank` capped at `r=8` |
| **🔴 Reject / Stop** | **CVE / DVC Phase 0** | **REJECT (MiniBatchKMeans)** | Exact `lm_head` pruning | `100%` exact greedy & `0` violations, **but** evaluated **`98.07%`** vocab (`27.1×` slower than RAM FP32); oracle `39.7%` |
| **🔴 Reject / Stop** | **CCEG Gate 0** | **STOP (training-free)** | Prompt-pinned FFN experts | Exact SwiGLU split passed, **but** even `B5-Oracle` @ `75%` hit **`+76.30%`** PPL (vs `5.66` B0) |
| **⚪ Blocked** | **EXP-4 (GPU RL) / EXP-5 (NPU)** | **NOT RUN** | RL reasoning / NPU power | Needs physical CUDA GPU / NPU + power sensor |

---

## 2. Full Side-by-Side Comparison Table

| Track | Branch | Commit | Type | Model / Scale | Tests Passing | Primary Measured Metric | Memory / Bytes | Latency / Speed | Quality / Exactness | Verdict |
|---|---|---|---|---|---:|---|---|---|---|---|
| **EXP-1 (PAL)** | `main` | `42a0704` | `LOCAL_MEAS` | 6 synthetic problems | — | `acc = 1.0000` (vs `0.5000` bare) | `196.55 MB` RSS | `0.094 ms` | `6/6` exact (`3` repaired) | **PASS** |
| **EXP-2 (`APEX2G`)** | `main` | `42a0704` | `LOCAL_MEAS` | Synthetic KV tensor | — | `18.29×` (`0.88` eff bits) | MSE `0.080499` | `0.966 ms` | Passed `< 0.15` MSE (`KIVI-2`/`PM-KVQ-2` **FAIL**) | **PASS** |
| **EXP-3 (FTS5+RRF)** | `main` | `42a0704` | `LOCAL_MEAS` | 8 queries (SQLite) | — | `recall@3 = 1.0000` | Disk-backed | `p50=0.399 ms`, `p95=0.463 ms` | `8/8` recalled@3 | **PASS** |
| **EXP-4 (SimpleTIR)** | `main` | `42a0704` | `PENDING` | — | — | `NOT_RUN_NO_GPU` | — | — | — | **BLOCKED** |
| **EXP-5 (CPU-NPU)** | `main` | `42a0704` | `PENDING` | — | — | `NOT_RUN_NO_NPU` | — | — | — | **BLOCKED** |
| **EXP-6 (`90PCT`)** | `main` | `42a0704` | `SIMULATION` | Random `int8` `16L×2048×5632` | — | `16.31 tok/s` (`1.30` dense) | `271.07 MB` RSS; `17.59 MB/tok` | `61.324 ms` | Synthetic only (NOT 32B) | **PARTIAL** |
| **EXP-6 (`HOT_CACHE`)** | `caa48ff` | `42a0704` | `SIMULATION` | Random `int8` `16L×2048×5632` | — | `7.43 tok/s`; `hit=0.364` | `350.16 MB` RSS; `11.18 MB/tok` | `2153.36 ms` (16 tok) | Bytes cut `~36%`, speed dropped | **PARTIAL** |
| **CNO-E** | `main` | `42a0704` | `SIMULATION` | Synthetic only | — | Beats `shared_diagonal` | `real_model: NOT_RUN` | — | Fails `independent_dense` | **SYNTHETIC** |
| **NPC Pro-Max** | `main` | `42a0704` | `LOCAL_MEAS` | `Qwen2.5-0.5B` (7×6×3=126) | `27` NPC / `61` repo | `3/42` NPC dom; `0/42` SVD dom | `1,785.06 MB` peak RSS | — | PPL `≤5%`: `16/42` pass, `26/42` fail (`report.json` @ `ebd8e6b`) | **REJECT** |
| **CVE / DVC Ph.0** | `feat/cve-dvc` | `48cd2a9` | `LOCAL_MEAS` | `Qwen2.5-0.5B` `embed_tokens` | `26` CVE / `87` repo | Best cand frac **`0.9807`** | `3.94 MB` meta; `255.21 MB/tok` | `615.42 ms` vs `22.72 ms` RAM | **`100.0%` greedy, `0` violations** | **REJECT** |
| **ALR Gate 0** | `feat/alr-gate0` | `c5df21c` | `LOCAL_MEAS` | `Qwen2.5-0.5B` layers `8–11` (`T=4`) | `18` ALR / `79` repo | `B7` MSE `0.0870`; `B8` mean `0.0465` | `58,464` extra params; `2,099.05 MiB` RSS | `90.4–106.0 ms` | PPL `19.21` (`+32.33%` vs `14.52`); `Neg2` `19.00` | **CONTINUE (Gate 1)** |
| **CCEG Gate 0** | `feat/cceg-gate0` | `de6563d` | `LOCAL_MEAS` | `Qwen2.5-0.5B` 24L (16 exp/L) | `18` CCEG / `79` repo | `f=0.75` `B8` PPL `17.80` (`+214.72%`) | `627.57 MB` stored BF16 | `6288 ms` (hook sim) | Reconstruction `PASS` (`<1e-6`), **Oracle `9.97` (`+76.30%`)** | **STOP** |
| **FSST Gate 0** | `feat/fsst-gate0` | `e703731` | `LOCAL_MEAS` | `Qwen2.5-0.5B` layer `12` (`N=16`) | `26` FSST / `87` repo | `B6_disc` out MSE `0.01269` | `71,680 B` state (`3.66×` < KV@256) | `1.784 ms/tok` vs `1.450`/`1.764` KV | `B6_disc` PPL `11.95` (`-0.96%`), AR `94.4%` | **HOLD** |

> *Note on test counts:* Each feature branch was branched independently from `main` (`42a0704`), so each branch's repo test total reflects `main` (`61` tests) plus only its own test suite (not yet merged together).

---

## 3. 32B-in-2GB Bottleneck Coverage Matrix

| Bottleneck (`Qwen2.5-32B-Instruct`, BF16) | Raw Size | Best Track Addressing It | Solved? |
|---|---:|---|---|
| **64 Transformer Layers (Weights)** | `58.13 GiB` | `ALR` (depth recurrence) / `EXP-6` (streaming) | **NO — Still Unsolved** |
| **Untied `embed_tokens + lm_head`** | `2.90 GiB` | `CVE/DVC` (rejected w/ `MiniBatchKMeans`); ALBERT factorize (untested) | **NO — Still Unsolved** |
| **KV Cache @ `T=4,096` ctx** | `1.00 GiB` | **`EXP-2` (`APEX2G`, `18.29×`)** & **`FSST` (SSM state, `~24×` theoretical)** | **PARTIAL (Component level)** |
| **Factual Recall Loss (when shrunk)** | Knowledge gap | **`EXP-3` (SQLite FTS5 + RRF RAG)** | **PARTIAL (External memory)** |
| **Arithmetic / Code Accuracy** | Reasoning gap | **`EXP-1` (PAL 1-shot self-repair)** | **PARTIAL (Tool execution)** |

---

## 4. Recommended Next Steps (Priority Order)

1. **ALR Gate 1** (highest upside): Scale calibration/held-out corpora (100s of sequences), unfreeze/LoRA-adapt `R_phi` to attack Gate D (`≤ 2%` PPL), and test state-intervention specificity.
2. **FSST Gate 0b** (fast diagnostic): Re-run `B5` vs `B6_cont` vs `B6_disc` vs `Neg` on **high-sensitivity layer `23`** (`+22.86%` zero-attn PPL Δ, `+50.0 pp` AR drop) instead of insensitive layer `12`.
3. **CVE/DVC v2** (if revisiting `lm_head`): Replace `MiniBatchKMeans` with **balanced/cosine clustering** + **PCA/SVD-rotated coordinate interval bounds** in an isolated subprocess.
4. **Repo hygiene:** Sync `README.md` / `EXPERIMENT_TRACKER.csv` / `research/cve_dvc_results.md` test counts (`26/87`) and merge only the validated winning branches into `main`.

---

## 5. Step Completion Log (Update Here After Every Step)

| Date | Step Completed | Branch / Commit | Key Metric Change | Updated By |
|---|---|---|---|---|
| `2027-01-01` | NPC Pro-Max results & `.gitignore` | `main` (`42a0704`) | `126` runs, `27`/`61` tests | Session |
| `2027-01-02` | CVE/DVC Phase 0 + review fixes | `feat/cve-dvc` (`48cd2a9`) | `0` violations, `98.07%` cand, `26`/`87` tests | Session |
| `2027-01-02` | ALR Gate 0 + review fixes | `feat/alr-gate0` (`c5df21c`) | `B7` `0.0870`, `B8` `19.21` PPL, `18`/`79` tests | Session |
| `2027-01-02` | CCEG Gate 0 + review fixes | `feat/cceg-gate0` (`de6563d`) | Oracle `9.97` (`+76.30%`), `18`/`79` tests → STOP | Session |
| `2027-01-02` | FSST Gate 0 + review fixes | `feat/fsst-gate0` (`e703731`) | `T*=70`, Gate A/D FAIL, `26`/`87` tests → HOLD | Session |
| `2027-01-02` | Created Master Comparison Table | `feat/fsst-gate0` | All 12 tracks consolidated | Session |
