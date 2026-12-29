# 01 — Architecture Decision Record (MADR 4.0)

## ADR-001: Primary Weight Quantization Baseline
- **Status**: Accepted
- **Context**: Stage 01 (`05_QUANTIZATION_RESEARCH.md`) showed that 4-bit weight quantization (`Q4_K_M`, `AWQ`, `GPTQ`) preserves >98% FP16 accuracy while delivering 2.5x–4x real speedups, whereas sub-4-bit PTQ (`AQLM`, `QuIP#`, `BiLLM`) lacks universal edge NPU/GPU kernels.
- **Decision**: Adopt **4-bit group-wise quantization (`W4A16` / `Q4_K_M`)** as the universal baseline, with **1.58-bit ternary (`BitNet b1.58` + `bitnet.cpp`/`T-MAC`)** as a dedicated CPU-first branch.
- **Consequences**: Guarantees immediate deployability across Laptop, Mobile, Jetson, and Raspberry Pi; avoids the storage-only trap.

## ADR-002: KV-Cache Compression & Eviction
- **Status**: Accepted
- **Context**: Long-context and Chain-of-Thought (CoT) reasoning saturate 4–16 GB edge RAM.
- **Decision**: Combine **GQA/MLA** (architectural) with **KIVI 2-bit asymmetric KV quantization** (`arXiv:2402.02750`) or **PM-KVQ** (`arXiv:2505.21206`) for long-CoT, plus **SnapKV** / **StreamingLLM** (`arXiv:2309.17453`) for bounded-RAM streaming.
- **Consequences**: 4x–8x KV-cache memory reduction; requires fused dequant-attention kernels on GPU.

## ADR-003: Reasoning Preservation Strategy
- **Status**: Accepted
- **Context**: Uniform <4-bit quantization and layer pruning degrade GSM8K/MATH by up to 70% (`arXiv:2501.03035`).
- **Decision**: Separate **intrinsic reasoning preservation** (step-aligned LoRA restoration, `PM-KVQ`, `TokenSkip`) from **system-level augmentation** (`PAL` local Python interpreter, `Cascade Routing`).
- **Consequences**: Protects math/code accuracy without conflating external tool-use with intrinsic model capability.

## ADR-004: Execution & Kernel Selection
- **Status**: Accepted
- **Context**: Decode is memory-bandwidth bound; prefill is compute-bound.
- **Decision**: Use **verified existing kernels first** (`Marlin`, `llama.cpp`, `MLX`, `T-MAC`, `bitnet.cpp`, `FlashAttention-2`) selected dynamically by the Hardware Intelligence Engine, paired with **zero-extra-memory self-speculative decoding (`LayerSkip`)** or **`EAGLE-2`** where VRAM permits.
- **Consequences**: Eliminates custom-kernel maintenance risk while saturating hardware memory bandwidth.
