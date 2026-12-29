"""Memory Management Engine: KIVI-style KV cache quantization & StreamingLLM sinks."""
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
