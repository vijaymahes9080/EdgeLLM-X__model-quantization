# 06 — Performance Bottlenecks (Phase 5)

1. **Dequantization Overhead**: Dominant bottleneck for `Uniform_INT4_Sim` on PyTorch CPU—unpacking to FP32 negates memory-bandwidth savings.
2. **Memory Bandwidth**: Dominant bottleneck for autoregressive decode on 16 GB CPU-only laptops.
3. **Unsupported Kernels**: `torch 2.14.1+cpu` lacks native INT4 GEMV, `Marlin` (CUDA), and `T-MAC` LUT kernels.
4. **Tail Latency Variance**: `Adaptive_Mixed_INT4_INT8` showed P99 = `55.41 ms` (`std = 8.759 ms`) due to OS scheduling/cache effects on CPU.
