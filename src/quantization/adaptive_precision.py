"""Adaptive Mixed-Precision Engine: group-wise INT4/INT8 quantization & allocation."""
from typing import Dict, List, Tuple
import torch
import torch.nn as nn


def quantize_tensor_symmetric(w: torch.Tensor, bits: int = 4, group_size: int = 64) -> Tuple[torch.Tensor, float]:
    """Simulate group-wise symmetric quantization and return (dequantized_w, mse)."""
    orig_shape = w.shape
    flat = w.detach().float().reshape(-1)
    pad = (group_size - (flat.numel() % group_size)) % group_size
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, device=flat.device)])
    groups = flat.reshape(-1, group_size)
    qmax = (1 << (bits - 1)) - 1
    scales = groups.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax
    q = torch.clamp(torch.round(groups / scales), -qmax, qmax)
    deq = (q * scales).reshape(-1)[: w.numel()].reshape(orig_shape)
    mse = torch.mean((w.detach().float() - deq) ** 2).item()
    return deq, mse


def allocate_mixed_precision(
    sensitivities: Dict[str, float],
    high_prec_fraction: float = 0.25,
    low_bits: int = 4,
    high_bits: int = 8,
) -> Dict[str, int]:
    """Allocate higher bit-width to top-sensitivity layers and lower bits to bulk layers."""
    ranked: List[Tuple[str, float]] = sorted(sensitivities.items(), key=lambda x: x[1], reverse=True)
    n_high = max(1, int(len(ranked) * high_prec_fraction)) if ranked else 0
    alloc: Dict[str, int] = {}
    for idx, (name, _) in enumerate(ranked):
        alloc[name] = high_bits if idx < n_high else low_bits
    return alloc


def apply_simulated_quantization(model: nn.Module, bit_map: Dict[str, int], group_size: int = 64) -> float:
    """Apply in-place simulated quantization to Linear layers and return average MSE."""
    mses = []
    with torch.no_grad():
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and name in bit_map:
                deq, mse = quantize_tensor_symmetric(mod.weight, bits=bit_map[name], group_size=group_size)
                mod.weight.copy_(deq.to(mod.weight.dtype))
                mses.append(mse)
    return sum(mses) / max(1, len(mses))
