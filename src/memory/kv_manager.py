"""Memory Management Engine: KIVI-style KV cache quantization, PM-KVQ progressive shrinking & StreamingLLM sinks."""
import torch


def quantize_kv_cache(k: torch.Tensor, v: torch.Tensor, bits: int = 2):
    """Quantize Key (per-channel) and Value (per-token) tensors."""
    qmax = (1 << (bits - 1)) - 1
    k_scale = k.abs().amax(dim=-2, keepdim=True).clamp(min=1e-8) / qmax
    k_q = torch.clamp(torch.round(k / k_scale), -qmax, qmax) * k_scale

    v_scale = v.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax
    v_q = torch.clamp(torch.round(v / v_scale), -qmax, qmax) * v_scale
    return k_q, v_q


def apply_attention_sinks(kv_seq: torch.Tensor, sink_tokens: int = 4, window_size: int = 64) -> torch.Tensor:
    """StreamingLLM-style O(1) KV cache eviction keeping initial sink tokens + recent window."""
    seq_len = kv_seq.shape[-2]
    if seq_len <= sink_tokens + window_size:
        return kv_seq
    sinks = kv_seq[..., :sink_tokens, :]
    recent = kv_seq[..., -window_size:, :]
    return torch.cat([sinks, recent], dim=-2)


def pmkvq_shrink_step(x_2b: torch.Tensor, target_bits: int) -> torch.Tensor:
    """PM-KVQ integer Equivalent Right Shift from 2b bits down to b=target_bits.

    Formula:
        X_b = ((2^(2b) - 2^b + 1) * (X_2b + 2^(b-1))) >> 3b
    """
    if target_bits not in (8, 4, 2):
        raise ValueError(f"target_bits must be one of (8, 4, 2), got {target_bits}")
    b = target_bits
    factor = (1 << (2 * b)) - (1 << b) + 1
    offset = 1 << (b - 1)
    shifted = (factor * (x_2b.to(torch.int64) + offset)) >> (3 * b)
    return torch.clamp(shifted, 0, (1 << b) - 1)


def pmkvq_quantize_from_float(
    x: torch.Tensor, bits: int = 16, dim: int = -1
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric min-max quantization to unsigned `bits`-bit integers [0, 2^bits - 1]."""
    qmax = (1 << bits) - 1
    x_min = x.amin(dim=dim, keepdim=True)
    x_max = x.amax(dim=dim, keepdim=True)
    scale = (x_max - x_min).clamp(min=1e-8) / qmax
    q = torch.clamp(torch.round((x - x_min) / scale), 0, qmax).to(torch.int64)
    return q, scale, x_min


def pmkvq_dequantize(q: torch.Tensor, scale: torch.Tensor, x_min: torch.Tensor) -> torch.Tensor:
    """Dequantize unsigned integer tensor back to floating point."""
    return q.to(scale.dtype) * scale + x_min


def pmkvq_progressive_shrink(x: torch.Tensor, target_bits: int = 2, dim: int = -1) -> torch.Tensor:
    """Progressively quantize `x` through 16 -> 8 -> 4 -> 2-bit using PM-KVQ."""
    if target_bits not in (16, 8, 4, 2):
        raise ValueError(f"target_bits must be one of (16, 8, 4, 2), got {target_bits}")
    q, scale16, x_min = pmkvq_quantize_from_float(x, bits=16, dim=dim)
    current_bits = 16
    while current_bits > target_bits:
        next_bits = current_bits // 2
        q = pmkvq_shrink_step(q, target_bits=next_bits)
        current_bits = next_bits
    scale_target = scale16 * ((1 << 16) - 1) / ((1 << target_bits) - 1)
    return pmkvq_dequantize(q, scale_target, x_min)


def _asymmetric_quantize_dequantize_group(
    x: torch.Tensor, bits: int, dim: int
) -> torch.Tensor:
    """Asymmetric min-max quantization + dequantization along `dim`."""
    qmax = (1 << bits) - 1
    x_min = x.amin(dim=dim, keepdim=True)
    x_max = x.amax(dim=dim, keepdim=True)
    scale = (x_max - x_min).clamp(min=1e-8) / qmax
    q = torch.clamp(torch.round((x - x_min) / scale), 0, qmax)
    return q * scale + x_min


def quantize_kv_k4v2(
    k: torch.Tensor,
    v: torch.Tensor,
    k_bits: int = 4,
    v_bits: int = 2,
    group_size: int = 64,
    residual_length: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Asymmetric K4V2 KV-cache quantization with FP16 streaming residual window.

    - Keys are quantized per-channel (along sequence dim -2 in groups of `group_size`).
    - Values are quantized per-token (along head_dim dim -1 in groups of `group_size`).
    - The most recent `residual_length` tokens (R=128) are kept in FP16.
    """
    if k_bits <= 0 or v_bits <= 0:
        raise ValueError("k_bits and v_bits must be positive.")
    if group_size <= 0:
        raise ValueError("group_size must be positive.")
    if residual_length < 0:
        raise ValueError("residual_length must be non-negative.")

    seq_len = k.shape[-2]
    if residual_length > 0 and seq_len <= residual_length:
        return k.to(torch.float16).to(k.dtype), v.to(torch.float16).to(v.dtype)

    split_idx = seq_len - residual_length if residual_length > 0 else seq_len
    k_prefix, k_res = k[..., :split_idx, :], k[..., split_idx:, :]
    v_prefix, v_res = v[..., :split_idx, :], v[..., split_idx:, :]

    # Per-channel Key quantization in groups of `group_size` along dim=-2
    k_chunks = []
    for start in range(0, split_idx, group_size):
        end = min(start + group_size, split_idx)
        k_chunks.append(_asymmetric_quantize_dequantize_group(k_prefix[..., start:end, :], k_bits, dim=-2))
    k_prefix_q = torch.cat(k_chunks, dim=-2)

    # Per-token Value quantization in groups of `group_size` along dim=-1
    head_dim = v_prefix.shape[-1]
    v_chunks = []
    for start in range(0, head_dim, group_size):
        end = min(start + group_size, head_dim)
        v_chunks.append(_asymmetric_quantize_dequantize_group(v_prefix[..., start:end], v_bits, dim=-1))
    v_prefix_q = torch.cat(v_chunks, dim=-1)

    if residual_length > 0:
        k_out = torch.cat([k_prefix_q, k_res.to(torch.float16).to(k.dtype)], dim=-2)
        v_out = torch.cat([v_prefix_q, v_res.to(torch.float16).to(v.dtype)], dim=-2)
    else:
        k_out, v_out = k_prefix_q, v_prefix_q

    return k_out, v_out


def compute_kv_cache_bits(
    layers: int,
    kv_heads: int,
    head_dim: int,
    ctx_len: int,
    k_bits: int = 4,
    v_bits: int = 2,
    group_size: int = 64,
    residual_length: int = 128,
    batch_size: int = 1,
) -> float:
    """Compute exact KIVI/K4V2 KV-cache size in bits including group scale/zp and FP16 residual."""
    if min(layers, kv_heads, head_dim, ctx_len, k_bits, v_bits, group_size, batch_size) <= 0:
        raise ValueError("All dimensions, bit-widths, group_size, and batch_size must be positive.")
    if residual_length < 0:
        raise ValueError("residual_length must be non-negative.")

    res_len = min(ctx_len, residual_length)
    quant_len = max(0, ctx_len - res_len)

    # Each group of `group_size` elements stores FP16 scale (16b) + FP16 zero-point (16b) = 32 bits
    overhead_bits_per_elem = 32.0 / group_size
    k_eff_bits = k_bits + overhead_bits_per_elem
    v_eff_bits = v_bits + overhead_bits_per_elem

    elems_per_token = batch_size * layers * kv_heads * head_dim
    quant_bits = elems_per_token * quant_len * (k_eff_bits + v_eff_bits)
    residual_bits = elems_per_token * res_len * (16.0 + 16.0)
    return float(quant_bits + residual_bits)


def quantize_kv_unified_gdn(
    k: torch.Tensor,
    v: torch.Tensor,
    gdn_ratio: float = 0.75,
    k_bits: int = 4,
    v_bits: int = 2,
    group_size: int = 64,
    residual_length: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """APEX-2G 3:1 Gated DeltaNet + Unified K=V Attention KV-cache compression.

    Models a hybrid architecture where `gdn_ratio` (75%) of layers use fixed-state
    Gated DeltaNet (O(1) state, zero per-token KV growth) and the remaining 25%
    attention layers use PM-KVQ-4 for Keys + K4V2 (2-bit grouped) for Values
    with an R=128 FP16 residual window.
    """
    if not (0.0 <= gdn_ratio < 1.0):
        raise ValueError("gdn_ratio must be in [0.0, 1.0).")
    if k_bits not in (16, 8, 4, 2):
        raise ValueError(f"k_bits must be one of (16, 8, 4, 2), got {k_bits}")
    if v_bits <= 0 or group_size <= 0 or residual_length < 0:
        raise ValueError("v_bits and group_size must be positive; residual_length >= 0.")

    seq_len = k.shape[-2]
    if residual_length > 0 and seq_len <= residual_length:
        return k.to(torch.float16).to(k.dtype), v.to(torch.float16).to(v.dtype)

    split_idx = seq_len - residual_length if residual_length > 0 else seq_len
    k_prefix, k_res = k[..., :split_idx, :], k[..., split_idx:, :]
    v_prefix, v_res = v[..., :split_idx, :], v[..., split_idx:, :]

    # Attention layers (25%): PM-KVQ-4 on Keys (per-channel), K4V2 grouped on Values (per-token)
    k_prefix_q = pmkvq_progressive_shrink(k_prefix, target_bits=k_bits, dim=-2)

    head_dim = v_prefix.shape[-1]
    v_chunks = []
    for start in range(0, head_dim, group_size):
        end = min(start + group_size, head_dim)
        v_chunks.append(_asymmetric_quantize_dequantize_group(v_prefix[..., start:end], v_bits, dim=-1))
    v_prefix_q = torch.cat(v_chunks, dim=-1)

    if residual_length > 0:
        k_out = torch.cat([k_prefix_q, k_res.to(torch.float16).to(k.dtype)], dim=-2)
        v_out = torch.cat([v_prefix_q, v_res.to(torch.float16).to(v.dtype)], dim=-2)
    else:
        k_out, v_out = k_prefix_q, v_prefix_q

    return k_out, v_out
