# 02 — Candidate Architectures (A, B, C)

## Candidate A — Conservative, Reproducible & Immediately Deployable
- **Stack**: `GQA` model (e.g., Llama-3.2-3B / Qwen2.5-7B) + `GGUF Q4_K_M` or `AWQ W4A16` + `llama.cpp` / `MLX` / `Marlin` + `StreamingLLM` (attention sinks).
- **Data & Execution Flow**: Static 4-bit weight load via `mmap` $\rightarrow$ FP16/BF16 KV cache (or Q8_0 KV) $\rightarrow$ SIMD/Metal/CUDA GEMV decode.
- **Hardware/Training**: Runs on Laptop, Mobile, Jetson, RPi 5. **Zero retraining required**.
- **Pros/Cons**: 100% reproducible today; leaves 2x–3x potential KV/reasoning/speculative gains on the table.
- **Failure Scenario**: Long-CoT (>8K tokens) OOMs on 4–8 GB devices; 4-bit math degrades on hard AIME/MATH tasks.

## Candidate B — Aggressive Compression with Reasoning Preservation (Selected)
- **Stack**: `Hardware Intelligence Engine` + `Model Intelligence Engine` $\rightarrow$ **Sensitivity-Guided Mixed-Precision** (`W4A16` bulk + `FP16/INT8` sensitive attention/output layers) + **Step-Aligned LoRA Restoration** (`arXiv:2501.03035`) + **PM-KVQ / KIVI 2-bit KV** + **`LayerSkip` / `EAGLE-2` Speculative Decoding** + **`TokenSkip` CoT Compression** + **`PAL` local Python fallback**.
- **Algorithm Pseudocode**:
```text
1. Profile hardware h = ProbeHardware()  # RAM, BW, ISA, NPU, TDP
2. Profile model S = ProfileSensitivity(M, calib_reasoning_set)
3. Allocate precision P* = SolveParetoPrecision(M, S, h, min_reasoning_thresh)
4. If reasoning_drop(M_P*) > tau: Apply StepAlignedLoRA(M_P*, 300_traces)
5. Deploy on Runtime(h): KIVI/PM-KVQ + LayerSkip/EAGLE-2 + TokenSkip
```
- **Hardware/Training**: 3–5 min single-GPU LoRA restoration; runs on Laptop, Mobile, Jetson, RPi 5.
- **Pros/Cons**: Best accuracy-per-byte-per-watt; requires calibration + lightweight LoRA step.
- **Failure Scenario**: If target runtime lacks mixed-precision kernels, falls back to uniform `Q4_K_M`.

## Candidate C — Experimental Hardware-Model Co-Design with Adaptive Execution
- **Stack**: Native `BitNet b1.58` (ternary) or `Zamba` (Hybrid SSM-Attention) + `T-MAC` / `bitnet.cpp` LUT kernels + `PowerInfer-2` (NPU prefill + CPU/UFS-flash decode) + `DEER` dynamic early exit.
- **Hardware/Training**: Requires **full pretraining from scratch** (or heavy QAT).
- **Pros/Cons**: Highest theoretical efficiency (0.4 GB for 2B, 2.37x–6.17x CPU speedup); limited to models natively trained in 1.58-bit/SSM.
- **Failure Scenario**: Pretrained ecosystem is small; NPU delegates lack open 1.58-bit kernels.

| Criterion | Candidate A (Conservative) | Candidate B (Selected) | Candidate C (Experimental) |
| :--- | :--- | :--- | :--- |
| **Retraining Needed** | None | 3–5 min LoRA (optional) | Full Pretraining / QAT |
| **Reasoning Retention** | Good (4-bit) | **Highest** (Restored + PM-KVQ) | High (if trained at 3B+) |
| **Memory Efficiency** | ~3.5x–4x | **~5x–7x** (4-bit + 2-bit KV) | **~10x** (1.58-bit) |
| **Edge Deployability** | Immediate | **High (with fallback)** | Hardware/Model-limited |
