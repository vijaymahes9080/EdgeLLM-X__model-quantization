# EdgeLLM-X — Single Master Comparison Table (Ranked Best → Worst)

**Updated:** `2027-01-02` · **Hardware:** Windows 11 · Ryzen 7 7730U (8C/16T, AVX2) · `15.34 GiB` RAM · CPU-only · **Target:** 32B in ≤ 2 GB RAM (offline)

| Rank | Method / Track | Type | Branch (`Commit`) | Target / What It Does | Best Result | Memory / Bytes | Speed / Latency | Quality / Exactness | Tests | Status |
| :---: | :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **1** | **EXP-1 (PAL 1-shot)** | `SUPPORT` | `main` (`42a0704`) | Exact math & code self-repair | `acc = 1.0000` (vs `0.5000`) | `196.55 MB` RSS | `0.094 ms` | `6/6` exact (`3` repaired) | — | **🥇 PASS** |
| **2** | **EXP-2 (`APEX2G`)** | `SUPPORT` | `main` (`42a0704`) | KV-cache compression (3:1 GDN) | **`18.29×`** (`0.88` eff bits) | MSE `0.080499` | `0.966 ms` | Passed `< 0.15` MSE | — | **🥇 PASS** |
| **3** | **EXP-3 (SQLite FTS5 + RRF)** | `SUPPORT` | `main` (`42a0704`) | External factual recall (RAG) | `recall@3 = 1.0000` | Disk-backed | `p50=0.399 ms` / `p95=0.463 ms` | `8/8` recalled@3 | — | **🥇 PASS** |
| **4** | **ALR Gate 0 (`ALR-C` / `ALR-E`)** | `REAL` | `feat/alr-gate0` (`c5df21c`) | Layer-depth recurrence (`L8–11`, `T=4`) | `B7` MSE `0.0870` · `B8` `0.0465` | `58,464` extra · `2,099.05 MiB` RSS | `90.4–106.0 ms` | PPL `19.21` (`+32.33%` vs `14.52`) | `18/79` | **🥈 BEST RESEARCH (→ Gate 1)** |
| **5** | **FSST Gate 0 (`Selective SSM`)** | `REAL` | `feat/fsst-gate0` (`e703731`) | Attn `L12` → diagonal SSM (`N=16`) | `3.66×` smaller state (`T*=70`) | `71,680 B` state (vs `262,144 B` KV) | `1.784 ms/tok` vs `1.450`/`1.764` KV | `B6_disc` PPL `11.95` (`-0.96%`) · AR `94.4%` | `26/87` | **🟡 HOLD (Gate A/D FAIL)** |
| **6** | **EXP-6 (`FLASH_SPARSE_90PCT`)** | `SIM` | `main` (`42a0704`) | Synthetic SSD FFN streaming | `16.31 tok/s` (vs `1.30` dense) | `271.07 MB` RSS · `17.59 MB/tok` | `61.324 ms` | Random `int8` `16L` (not 32B) | — | **🟡 PARTIAL (SIM)** |
| **7** | **EXP-6 (`HOT_CACHE`)** | `SIM` | `caa48ff` (`42a0704`) | Synthetic FFN + bundle cache | `hit = 0.364` · `-36%` bytes/tok | `350.16 MB` RSS · `11.18 MB/tok` | `7.43 tok/s` (slower) | Random `int8` `16L` (not 32B) | — | **🟡 PARTIAL (SIM)** |
| **8** | **CNO-E** | `SIM` | `main` (`42a0704`) | Shared operator dictionary | Beats `shared_diagonal` | `real_model: NOT_RUN` | — | Fails `independent_dense` | — | **🟡 SYNTHETIC ONLY** |
| **9** | **NPC Pro-Max** | `REAL` | `main` (`42a0704`) | Structured weight compilation (126 runs) | `3/42` NPC dom · `0/42` SVD dom | `1,785.06 MB` peak RSS | — | PPL `≤5%`: `16/42` pass (`ebd8e6b`) | `27/61` | **🔴 REJECT** |
| **10** | **CVE / DVC Phase 0** | `REAL` | `feat/cve-dvc` (`48cd2a9`) | Certified `lm_head` vocab pruning | Best cand frac `0.9807` | `3.94 MB` meta · `255.21 MB/tok` | `615.42 ms` vs `22.72 ms` RAM | `100%` greedy · `0` violations | `26/87` | **🔴 REJECT** |
| **11** | **CCEG Gate 0** | `REAL` | `feat/cceg-gate0` (`de6563d`) | Training-free SwiGLU expert pruning | `f=0.75` `B8` PPL `17.80` (`+214.7%`) | `627.57 MB` BF16 stored | `6,288 ms` (hook sim) | Exact split PASS · Oracle `9.97` (`+76.3%`) | `18/79` | **🔴 STOP** |
| **12** | **EXP-4 (`SimpleTIR` RL)** | `PENDING` | `main` (`42a0704`) | GPU RL tool reasoning | `NOT_RUN_NO_GPU` | — | — | Needs CUDA GPU | — | **⚪ BLOCKED** |
| **13** | **EXP-5 (`CPU-NPU` Power)** | `PENDING` | `main` (`42a0704`) | NPU placement & power | `NOT_RUN_NO_NPU` | — | — | Needs physical NPU + sensor | — | **⚪ BLOCKED** |

> **Notes:** `SUPPORT` = auxiliary component (`EXP-1..3`) · `REAL` = real `Qwen2.5-0.5B` measurement · `SIM` = synthetic benchmark only (not 32B) · Tests show `track/repo` (each branch starts from `main` `61` tests).  
> **Key Caveats:** `ALR` Gate 0 `Neg2` slightly beat `B8` on KL/PPL (`0.4330`/`19.00` vs `0.4356`/`19.21`) on tiny `10/10` split. `FSST` Gate 0 ran on insensitive layer `12`. `NPC` `report.json` is from `ebd8e6b` (before `ebb0c32` fixes). `EXP-2` `KIVI-2` (`0.646725`) & `PM-KVQ-2` (`0.300606`) failed MSE.
