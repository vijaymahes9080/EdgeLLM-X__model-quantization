# 15 — Research Hypotheses (Falsifiable)

| ID | Hypothesis | Baseline | Independent Variable | Dependent Variable | Rejection Criteria |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **H1** | Sensitivity-guided mixed precision (`Q4_K_M` + FP16/INT8 attention) + Step-LoRA outperforms uniform 4-bit on math reasoning | Uniform `AWQ`/`Q4_K_M` | Mixed-precision + 300-trace Step-LoRA | GSM8K / MATH accuracy | $<1.5\%$ gain or $>10\%$ latency penalty |
| **H2** | `KIVI` / `PM-KVQ` 2-bit KV cache preserves long-CoT reasoning at 4x–8x less KV memory | FP16 KV cache | 2-bit `PM-KVQ` | Long-CoT accuracy & max context | $>3\%$ accuracy drop vs FP16 KV |
| **H3** | `TokenSkip` (40% CoT reduction) + `PAL` cuts edge latency by $\ge 35\%$ without losing GSM8K accuracy | Uncompressed CoT | `TokenSkip` + `PAL` | End-to-end latency & GSM8K | $>1\%$ GSM8K drop or $<25\%$ speedup |
| **H4** | `LayerSkip` / `EAGLE-2` achieves $\ge 1.7\times$ lossless speedup on 16 GB Laptop/Jetson | Static autoregressive decode | Speculative depth & draft tree | Sustained tok/s | $<1.3\times$ speedup or $>5\%$ energy/tok increase |
| **H5** | `bitnet.cpp` / `T-MAC` 1.58-bit beats `Q4_K_M` `llama.cpp` on RPi 5 CPU tok/s and J/token | `llama.cpp` `Q4_K_M` | 1.58-bit ternary + LUT kernels | Sustained tok/s & J/token | $<1.2\times$ speedup on RPi 5 |
