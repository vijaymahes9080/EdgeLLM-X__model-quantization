# EDGE-LLM-X — Cluster B, Admiralty Code Matrix & ExecuTorch Delegation

## 1. Cluster B: Extreme Quantization (4-Bit to 1.58-Bit)
- **Native Ternary (`W1.58A8`) — `BitNet b1.58 2B4T`**: `{-1, 0, +1}` weights, 8-bit activations, `ReLU²`, `subln`, `128,256` vocab, `4,096` ctx; `0.40 GB` non-embedding RAM, `0.028 J/tok`, `58.38%` GSM8K. Requires `bitnet.cpp` / `T-MAC` LUTs (`11.1 tok/s` on RPi, `60–70%` energy cut over `llama.cpp`).
- **GGUF K-Quants**: `Q4_K_M` (`~4.9 bpw`), `Q5_K_M` (`~5.7 bpw`), `Q8_0` (`8.5 bpw`).
- **Low-Bit Fine-Tuning**: `QLoRA` (`94–97%` full FT) + `DoRA` (`+1–4` pts) = `QDoRA` (`96–98%` full FT, `70B` on `48 GB` GPU).
- **Mobile/NPU Formats**: `XNNPACK`/`Vulkan` (`4-bit` group `32`/`128` + dynamic `8-bit` act), Qualcomm `QNN` (`W4A16`), Arm `Ethos-U` (`A8W4`).

## 2. Admiralty Code Source Evaluation Matrix (NATO AJP-2.1)
- **Axes**: Source Reliability (`A`–`F`) $\times$ Information Credibility (`1`–`6`) $\rightarrow$ 5 Operational Confidence Bands:
  - **Band 1 (Very High)**: `A1`
  - **Band 2 (High)**: `A2, A3, B1, B2, C1`
  - **Band 3 (Medium)**: `A4, B3, B4, B6, C2, C3, D1, D2, F1, F2`
  - **Band 4 (Low)**: `C4, C5, D3–D5, E1–E4, F3, F4`
  - **Band 5 (Very Low)**: `D6, E5, E6, F5, F6`

## 3. ExecuTorch Backend Delegation
- **AOT Pipeline**: `torch.export.export()` (Export IR, `<300` Core ATen ops) $\rightarrow$ `PTQ/QAT` $\rightarrow$ `to_edge_transform_and_lower(partitioner=[XnnpackPartitioner() | CoreMLPartitioner() | QnnPartitioner()])` $\rightarrow$ `.to_executorch()` (`.pte` FlatBuffer, `~50 KB` C++ runtime).
- **Caveats**: `XNNPACK` duplicates tied embeddings (`llama.cpp` is 1.1–2.3× faster on S25 single-query SDPA due to Core ATen `RMSNorm`/`RoPE` decomposition); `Vulkan` group size `32` can thrash GPU cache on Pixel 9 Pro XL; `QNN` requires static `W4A16` with 16-bit embeddings / 8-bit LM-head; `Arm Ethos-U85 / VGF` lowers Gated DeltaNet to TOSA.
