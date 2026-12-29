# 14 — Research Limitations

1. **CPU-Only Host**: No CUDA GPU, Mobile NPU, or RAPL energy meter was available; GPU (`Marlin`, `FlashAttention-2`), NPU (`Hexagon QNN`), and `J/token` measurements are **NOT EXPERIMENTALLY VERIFIED** on this machine.
2. **Scale**: Experiments ran on a 4-layer Transformer (`50.4 MB` FP32) rather than 7B–70B checkpoints to respect the `8.23 GB` available RAM limit.
3. **Simulated INT4**: PyTorch CPU lacks native packed INT4 GEMV kernels; real INT4 speedups require `llama.cpp` or `T-MAC`.
