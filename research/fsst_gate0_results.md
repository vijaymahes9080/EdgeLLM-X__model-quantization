# EdgeLLM-X — FSST Gate 0 Experimental Results (`LOCAL MEASUREMENT`)

**Model:** `models/qwen2.5-0.5b/model.safetensors` (`988,097,824` B BF16 on disk, SHA-256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`)
**Runtime:** Python `3.12.10`, `torch 2.14.1+cpu`, `transformers 5.27.1`, CPU-only (`Windows-11-10.0.26200-SP0`)
**Experiment Config:** Layer `12` single-block replacement (`23` other layers frozen), `N_state=16`, `d_conv=4`, `dt_rank=16`, `60` steps, seeds `[0, 1, 2]`, `lr=0.002`

## 1. Main Results Table (`LOCAL MEASUREMENT` — 3-seed mean)

Reference GQA KV cache at `T=256` (FP32, 1 layer): **`262,144` B** (`1,024` B/tok). Break-even `T*`: SSM = **`70.0` tokens**, LinearAttn = **`56.1` tokens**.

| Method | Params | Serialized Bytes (B) | State B (vs KV @ T=256) | Output MSE | Cont Perturb MSE | Disc Perturb MSE | Val PPL (rel Δ) | KL to B0 | Assoc Recall (%) | RSS (MB) | Decode ms/tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 (dense teacher) | `1,836,160` | `7,344,640` | `262,144` (`1.00x`) | `0.00000` | `0.00000` | `0.00000` | `12.07` (`+0.00%`) | `0.0000` | `91.7%` | `2172.0` | `1.450` (@T=64) / `1.764` (@T=256) |
| B3 (linear attn) | `1,634,304` | `6,537,678` | `57,408` (`4.57x` smaller) | `0.00711` ± `0.00010` | `0.00639` | `0.00462` | `12.02` (`-0.41%`) | `0.0321` | `91.7%` | `2237.6` | `1.424` |
| B5 (`L_output` only) | `1,683,584` | `6,735,199` | `71,680` (`3.66x` smaller) | `0.01302` ± `0.00660` | `0.00115` | `0.00630` | `12.13` (`+0.50%`) | `0.0390` | `91.7%` | `2253.3` | `1.784` |
| B6_cont (`L_output + L_resp_cont`) | `1,683,584` | `6,735,199` | `71,680` (`3.66x` smaller) | `0.01421` ± `0.00865` | `0.00115` | `0.00673` | `12.15` (`+0.68%`) | `0.0407` | `91.7%` | `2250.6` | `1.724` |
| B6_disc (`L_output + L_resp_disc`) | `1,683,584` | `6,735,199` | `71,680` (`3.66x` smaller) | `0.01269` ± `0.00801` | `0.00113` | `0.00645` | `11.95` (`-0.96%`) | `0.0347` | `94.4%` | `2236.9` | `1.675` |
| Neg (shuffled `Δ_teacher`) | `1,683,584` | `6,735,199` | `71,680` (`3.66x` smaller) | `0.01374` ± `0.00796` | `0.00114` | `0.00653` | `12.15` (`+0.68%`) | `0.0400` | `91.7%` | `2240.4` | `1.790` |

> *Note:* All `B5`, `B6_cont`, `B6_disc`, and `Neg` runs use identical `SelectiveSSMTransplant` architecture, parameter count, steps, optimizer, and seeds.

## 2. Layer Sensitivity Profile (`LOCAL MEASUREMENT`)

| Layer | Zero-Attn KL | Zero-Attn PPL Δ | Assoc Recall Drop | Disc Perturb Rel Δ |
|---:|---:|---:|---:|---:|
| `0` | `6.2300` | `+70940.86%` | `+83.3 pp` | `0.2911` |
| `6` | `0.0264` | `-0.13%` | `+8.3 pp` | `0.4261` |
| `12` | `0.0346` | `-1.70%` | `+0.0 pp` | `0.5615` |
| `18` | `0.0195` | `+1.66%` | `+0.0 pp` | `0.4734` |
| `23` | `0.1848` | `+22.86%` | `+50.0 pp` | `0.3570` |

## 3. Gates A–F Evaluation

| Gate | Criterion | Result | Evidence |
|---|---|---|---|
| **Gate A** | `B6_cont` or `B6_disc` beats `B5` & `Neg` at equal params/steps | **FAIL** | B5 out=0.01302/cont=0.00115/disc=0.00630/ppl=12.13; B6_cont out=0.01421/cont=0.00115/ppl=12.15; B6_disc out=0.01269/disc=0.00645/ppl=11.95; Neg out=0.01374/cont=0.00114/ppl=12.15. |
| **Gate B** | Persistent state bytes strictly < KV cache past `T*` | **PASS** | SSM state 71,680 B < KV@256 262,144 B (break-even T*=70.0 tokens). |
| **Gate C** | `≤ 2%` rel PPL Δ & `≤ 1 pp` assoc recall drop (full reasoning/factual suites pending) | **PASS (GATE 0 ONLY — FULL SUITES PENDING)** | Best B6 rel PPL Δ=-0.96%, assoc recall drop=-2.8 pp. Full reasoning/factual suites PENDING VALIDATION. |
| **Gate D** | CPU decode latency competitive with dense baseline | **FAIL** | SSM decode_step=1.784 ms/tok vs KV-cached dense attn=1.450 ms/tok (@T=64) / 1.764 ms/tok (@T=256); full T=64 prefill=2.648 ms/pass. |
| **Gate E** | Sensitivity-selected hybrid beats random (Stage 6) | **PENDING VALIDATION** | Hybrid selection vs random is scheduled for Stage 6 after Gate 0. |
| **Gate F** | 2 GB physical target RAM & whole-model feasibility | **PENDING VALIDATION** | Physical 2 GB target RAM and whole-model weight-storage compression not tested locally. |

## 4. Verdict & Next Step

**Verdict:** **HOLD / STOP FOR REVIEW**

Gate 0 results do not show a clean, unambiguous win across both objective separation (Gate A) and quality retention (Gate C) on the single-layer Qwen2.5-0.5B CPU probe. Review `report.json` before investing in multi-layer transplantation.

### Caveats
- `research/calibration.txt` (10 sentences) and `research/heldout.txt` (10 sentences) are tiny Gate 0 smoke splits; full reasoning/factual/long-context benchmarks remain `PENDING VALIDATION`.
- On-disk `Qwen2.5-0.5B` weights are BF16 (`988,097,824` B); CPU execution uses FP32 for numerical stability without BF16 hardware instructions.
- Raw per-seed run records are stored in `research/fsst_gate0_run/report.json`.
