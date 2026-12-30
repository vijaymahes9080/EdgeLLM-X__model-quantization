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
