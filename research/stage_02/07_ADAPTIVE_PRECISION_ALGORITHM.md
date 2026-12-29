# 07 — Adaptive Mixed-Precision Algorithm

## 1. Supported Bit-Widths & Formats
Evaluates `INT2`, `INT3`, `INT4`, `INT5`, `INT6`, `INT8`, `FP8` (E4M3), `FP16`, `BF16`, and `1.58-bit Ternary` (where supported by `bitnet.cpp`/`T-MAC`).

## 2. Sensitivity-Guided Allocation Algorithm
```text
Input: Tensor groups G, sensitivity scores Omega_g, hardware supported set B(h), memory budget M_max
1. Initialize all groups g in G to baseline b_g = 4-bit (or highest common supported).
2. Lock Norm layers to FP16, Embeddings/LM-Head to INT8/Q6_K.
3. While Memory(b) > M_max:
     Select group g with lowest (Omega_g * delta_error(b_g -> b_g - 1)) / bytes_saved(g)
     Downgrade b_g (e.g., 4-bit -> 3-bit or 2-bit) if b_g - 1 in B(h)
4. If Memory(b) < M_max:
     Upgrade highest-Omega_g attention/down_proj groups to 5-bit/6-bit/8-bit.
```

## 3. Runtime Fallback Strategies
- **No arbitrary mixed-precision kernel on Mobile NPU**: Fall back to uniform **W4A16** or **W8A8** (`SmoothQuant`).
- **No sub-4-bit LUT kernel**: Prohibit INT2/INT3 selection; use **GGUF `Q4_K_M`** (which natively implements super-block mixed 4/6-bit) instead.
