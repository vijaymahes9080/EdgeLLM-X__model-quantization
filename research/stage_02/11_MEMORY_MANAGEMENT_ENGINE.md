# 11 — Extreme Memory Management Engine

## 1. Three Distinct Deployment Modes
1. **Resident Single-Device**: Model + quantized KV cache fits in RAM/VRAM. Uses `KIVI` (2-bit KV), `PagedAttention`, `SnapKV`, and `RadixAttention` prefix caching.
2. **Storage-Backed Inference**: Model > DRAM. Uses `mmap` + `LLM in a flash` (windowing + row-column bundling) or `PowerInfer-2` (UFS 4.0 pipelining). *Never equated with resident inference in latency.*
3. **Distributed Edge Execution**: `Prima.cpp` (pipelined-ring over Wi-Fi) or `LinguaLinked` (across trusted Android devices).

## 2. Memory Hierarchy & Packing
- **Tensor Packing**: Hardware-specific layouts (`T-MAC` bit-serial LUT packing, `Marlin` 16x64 tile packing, `GGUF` super-blocks) eliminate runtime bit-unpacking bottlenecks.
- **Memory Pooling**: Pre-allocated KV-cache page pools prevent OS `malloc` fragmentation on 4–8 GB devices.
