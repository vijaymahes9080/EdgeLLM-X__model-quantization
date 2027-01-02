"""Exact disjoint SwiGLU FFN channel partitioning and activation profiling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F

PartitionStrategy = Literal["random", "weight_norm", "activation_contrib"]
VALID_STRATEGIES: tuple[PartitionStrategy, ...] = (
    "random",
    "weight_norm",
    "activation_contrib",
)


@dataclass(frozen=True)
class SwiGLUExpertPartition:
    """Disjoint partition of a SwiGLU FFN's intermediate channels into experts.

    Every intermediate channel index ``c in [0, intermediate_size)`` appears
    in exactly one expert group and indexes ``gate_proj[c, :]``,
    ``up_proj[c, :]``, and ``down_proj[:, c]`` consistently.
    """

    layer_idx: int
    hidden_size: int
    intermediate_size: int
    num_experts: int
    strategy: str
    expert_indices: tuple[tuple[int, ...], ...]
    bytes_per_element: int
    expert_bytes: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.intermediate_size <= 0 or self.hidden_size <= 0:
            raise ValueError("hidden_size and intermediate_size must be positive")
        if self.num_experts <= 0 or self.num_experts > self.intermediate_size:
            raise ValueError(
                f"num_experts={self.num_experts} must be in [1, {self.intermediate_size}]"
            )
        if len(self.expert_indices) != self.num_experts:
            raise ValueError(
                f"Expected {self.num_experts} expert groups, got {len(self.expert_indices)}"
            )
        if len(self.expert_bytes) != self.num_experts:
            raise ValueError(
                f"Expected {self.num_experts} expert_bytes entries, got {len(self.expert_bytes)}"
            )

        seen: set[int] = set()
        for e_idx, group in enumerate(self.expert_indices):
            if not group:
                raise ValueError(f"Expert {e_idx} in layer {self.layer_idx} is empty")
            for ch in group:
                if ch < 0 or ch >= self.intermediate_size:
                    raise ValueError(
                        f"Channel index {ch} out of range [0, {self.intermediate_size})"
                    )
                if ch in seen:
                    raise ValueError(
                        f"Duplicate channel index {ch} in layer {self.layer_idx}"
                    )
                seen.add(ch)

        if len(seen) != self.intermediate_size:
            missing = self.intermediate_size - len(seen)
            raise ValueError(
                f"Partition for layer {self.layer_idx} is missing {missing} channels"
            )

    @property
    def total_bytes(self) -> int:
        return sum(self.expert_bytes)

    def channel_tensor(self, expert_idx: int, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.tensor(self.expert_indices[expert_idx], dtype=torch.long, device=device)

    def channels_for_experts(self, expert_ids: tuple[int, ...] | list[int]) -> tuple[int, ...]:
        """Return sorted unique channel indices belonging to the given expert IDs."""
        seen: set[int] = set()
        for e_idx in expert_ids:
            if e_idx < 0 or e_idx >= self.num_experts:
                raise IndexError(
                    f"expert_idx={e_idx} out of range [0, {self.num_experts})"
                )
            seen.update(self.expert_indices[e_idx])
        return tuple(sorted(seen))

    def bytes_for_experts(self, expert_ids: tuple[int, ...] | list[int]) -> int:
        unique_ids = set(expert_ids)
        total = 0
        for e_idx in unique_ids:
            if e_idx < 0 or e_idx >= self.num_experts:
                raise IndexError(
                    f"expert_idx={e_idx} out of range [0, {self.num_experts})"
                )
            total += self.expert_bytes[e_idx]
        return total


@dataclass(frozen=True)
class ReconstructionReport:
    """Numerical agreement report between dense SwiGLU and partitioned sum."""

    layer_idx: int
    num_experts: int
    intermediate_size: int
    max_abs_err: float
    rel_err: float
    passed: bool
    atol: float


def _validate_swiglu_shapes(
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
) -> tuple[int, int]:
    if gate_weight.ndim != 2 or up_weight.ndim != 2 or down_weight.ndim != 2:
        raise ValueError("SwiGLU weights must all be 2D tensors")
    inter_g, hidden_g = gate_weight.shape
    inter_u, hidden_u = up_weight.shape
    hidden_d, inter_d = down_weight.shape
    if not (inter_g == inter_u == inter_d):
        raise ValueError(
            f"Mismatched intermediate_size: gate={inter_g}, up={inter_u}, down={inter_d}"
        )
    if not (hidden_g == hidden_u == hidden_d):
        raise ValueError(
            f"Mismatched hidden_size: gate={hidden_g}, up={hidden_u}, down={hidden_d}"
        )
    return hidden_g, inter_g


def dense_swiglu(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
) -> torch.Tensor:
    """Compute exact dense SwiGLU FFN: down(silu(gate(x)) * up(x))."""
    gated = F.silu(F.linear(x, gate_weight)) * F.linear(x, up_weight)
    return F.linear(gated, down_weight)


def masked_swiglu(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    channel_indices: torch.Tensor | tuple[int, ...] | list[int],
) -> torch.Tensor:
    """Compute SwiGLU FFN restricted strictly to ``channel_indices``."""
    if not isinstance(channel_indices, torch.Tensor):
        idx = torch.tensor(list(channel_indices), dtype=torch.long, device=gate_weight.device)
    else:
        idx = channel_indices.to(dtype=torch.long, device=gate_weight.device)

    if idx.numel() == 0:
        return torch.zeros_like(x)

    g_sub = gate_weight.index_select(0, idx)
    u_sub = up_weight.index_select(0, idx)
    d_sub = down_weight.index_select(1, idx)
    gated = F.silu(F.linear(x, g_sub)) * F.linear(x, u_sub)
    return F.linear(gated, d_sub)


def _split_evenly(order: list[int], num_experts: int) -> tuple[tuple[int, ...], ...]:
    n = len(order)
    base, rem = divmod(n, num_experts)
    groups: list[tuple[int, ...]] = []
    start = 0
    for e_idx in range(num_experts):
        size = base + (1 if e_idx < rem else 0)
        chunk = sorted(order[start : start + size])
        groups.append(tuple(chunk))
        start += size
    return tuple(groups)


class ExpertPartitioner:
    """Partition a frozen dense SwiGLU FFN into disjoint experts."""

    def partition(
        self,
        layer_idx: int,
        gate_weight: torch.Tensor,
        up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        num_experts: int,
        *,
        strategy: PartitionStrategy = "weight_norm",
        activation_scores: torch.Tensor | None = None,
        seed: int = 0,
    ) -> SwiGLUExpertPartition:
        if strategy not in VALID_STRATEGIES:
            raise ValueError(
                f"Unknown partition strategy {strategy!r}; expected one of {VALID_STRATEGIES}"
            )
        hidden_size, intermediate_size = _validate_swiglu_shapes(
            gate_weight, up_weight, down_weight
        )
        if num_experts <= 0 or num_experts > intermediate_size:
            raise ValueError(
                f"num_experts={num_experts} must be in [1, {intermediate_size}]"
            )

        with torch.no_grad():
            if strategy == "random":
                gen = torch.Generator(device="cpu")
                gen.manual_seed(int(seed) + int(layer_idx) * 1009)
                order = torch.randperm(intermediate_size, generator=gen).tolist()
            elif strategy == "weight_norm":
                g_f = gate_weight.detach().float()
                u_f = up_weight.detach().float()
                d_f = down_weight.detach().float()
                scores = (
                    g_f.norm(dim=1) * u_f.norm(dim=1) * d_f.norm(dim=0)
                ).cpu()
                order = torch.argsort(scores, descending=True, stable=True).tolist()
            else:  # activation_contrib
                if activation_scores is None:
                    raise ValueError(
                        "activation_scores must be provided for strategy='activation_contrib'"
                    )
                if activation_scores.shape != (intermediate_size,):
                    raise ValueError(
                        f"activation_scores must have shape ({intermediate_size},), "
                        f"got {tuple(activation_scores.shape)}"
                    )
                order = torch.argsort(
                    activation_scores.detach().float().cpu(),
                    descending=True,
                    stable=True,
                ).tolist()

        expert_indices = _split_evenly(order, num_experts)
        bytes_per_elem = int(gate_weight.element_size())
        # Each channel stores one row of gate_proj, one row of up_proj, one col of down_proj = 3 * hidden_size
        expert_bytes = tuple(
            len(group) * 3 * hidden_size * bytes_per_elem for group in expert_indices
        )

        return SwiGLUExpertPartition(
            layer_idx=layer_idx,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            strategy=strategy,
            expert_indices=expert_indices,
            bytes_per_element=bytes_per_elem,
            expert_bytes=expert_bytes,
        )


class ActivationDemandProfiler:
    """Profiles exact per-channel SwiGLU output contribution norms.

    For each channel ``c``, computes:
        score[c] = mean_t ( |silu(gate[c] @ x_t) * (up[c] @ x_t)| * ||down[:, c]||_2 )

    Strictly causal with respect to whatever ``x`` is supplied: the caller is
    responsible for passing only prompt-prefix activations for deployable
    selectors (``B8``) or past-segment activations for ``B9``.
    """

    def score_channels(
        self,
        x: torch.Tensor,
        gate_weight: torch.Tensor,
        up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        *,
        down_col_norms: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_size, intermediate_size = _validate_swiglu_shapes(
            gate_weight, up_weight, down_weight
        )
        if x.shape[-1] != hidden_size:
            raise ValueError(
                f"Expected input last dim {hidden_size}, got {x.shape[-1]}"
            )
        if x.numel() == 0:
            raise ValueError("Input tensor x must be non-empty")

        with torch.no_grad():
            x_2d = x.detach().reshape(-1, hidden_size).float()
            g_f = gate_weight.detach().float()
            u_f = up_weight.detach().float()
            gated = F.silu(F.linear(x_2d, g_f)) * F.linear(x_2d, u_f)  # [N, I]
            if down_col_norms is None:
                d_norm = down_weight.detach().float().norm(dim=0)  # [I]
            else:
                d_norm = down_col_norms.detach().float().to(device=gated.device)
                if d_norm.shape != (intermediate_size,):
                    raise ValueError(
                        f"down_col_norms must have shape ({intermediate_size},), "
                        f"got {tuple(d_norm.shape)}"
                    )
            mean_abs_act = gated.abs().mean(dim=0)  # [I]
            return (mean_abs_act * d_norm).cpu()

    def score_experts(
        self,
        channel_scores: torch.Tensor,
        partition: SwiGLUExpertPartition,
    ) -> torch.Tensor:
        """Aggregate per-channel scores into per-expert mean scores."""
        if channel_scores.shape != (partition.intermediate_size,):
            raise ValueError(
                f"Expected ({partition.intermediate_size},) scores, "
                f"got {tuple(channel_scores.shape)}"
            )
        cs = channel_scores.detach().float().cpu()
        out = torch.empty(partition.num_experts, dtype=torch.float32)
        for e_idx, group in enumerate(partition.expert_indices):
            idx = torch.tensor(group, dtype=torch.long)
            out[e_idx] = cs.index_select(0, idx).mean()
        return out


def validate_full_reconstruction(
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    x: torch.Tensor,
    partition: SwiGLUExpertPartition,
    *,
    atol: float = 1e-5,
) -> ReconstructionReport:
    """Verify exact agreement between dense SwiGLU and sum of all disjoint experts."""
    _validate_swiglu_shapes(gate_weight, up_weight, down_weight)
    with torch.no_grad():
        x_f = x.detach().float()
        g_f = gate_weight.detach().float()
        u_f = up_weight.detach().float()
        d_f = down_weight.detach().float()

        ref = dense_swiglu(x_f, g_f, u_f, d_f)
        acc = torch.zeros_like(ref)
        for group in partition.expert_indices:
            acc = acc + masked_swiglu(x_f, g_f, u_f, d_f, group)

        diff = (ref - acc).abs()
        max_abs_err = float(diff.max().item())
        ref_norm = float(ref.norm().item())
        rel_err = float(diff.norm().item() / max(ref_norm, 1e-12))
        passed = bool(max_abs_err <= atol)

    return ReconstructionReport(
        layer_idx=partition.layer_idx,
        num_experts=partition.num_experts,
        intermediate_size=partition.intermediate_size,
        max_abs_err=max_abs_err,
        rel_err=rel_err,
        passed=passed,
        atol=atol,
    )
