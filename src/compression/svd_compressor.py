"""Structural Compression Engine: SVD low-rank decomposition."""
import torch
import torch.nn as nn


def svd_compress_linear(layer: nn.Linear, rank_ratio: float = 0.5) -> nn.Sequential:
    """Factorize a Linear(in, out) into two dense low-rank Linear layers."""
    w = layer.weight.detach().float()
    out_f, in_f = w.shape
    rank = max(1, int(min(out_f, in_f) * rank_ratio))
    u, s, vh = torch.linalg.svd(w, full_matrices=False)
    u_r = u[:, :rank] * s[:rank].unsqueeze(0)
    vh_r = vh[:rank, :]
    first = nn.Linear(in_f, rank, bias=False)
    second = nn.Linear(rank, out_f, bias=layer.bias is not None)
    with torch.no_grad():
        first.weight.copy_(vh_r)
        second.weight.copy_(u_r)
        if layer.bias is not None:
            second.bias.copy_(layer.bias.detach())
    return nn.Sequential(first, second)
