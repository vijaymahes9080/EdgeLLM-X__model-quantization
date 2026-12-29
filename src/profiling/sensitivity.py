"""Model Intelligence Engine: layer/tensor sensitivity and outlier profiling."""
from typing import Dict
import torch
import torch.nn as nn


def compute_tensor_sensitivity(model: nn.Module) -> Dict[str, float]:
    """Compute L2-norm + outlier-ratio sensitivity score per linear layer."""
    scores: Dict[str, float] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            w = mod.weight.detach().float()
            mean_abs = w.abs().mean().clamp(min=1e-8)
            outlier_ratio = (w.abs().max() / mean_abs).item()
            l2 = w.pow(2).mean().sqrt().item()
            scores[name] = round(l2 * (1.0 + 0.1 * outlier_ratio), 6)
    return scores
