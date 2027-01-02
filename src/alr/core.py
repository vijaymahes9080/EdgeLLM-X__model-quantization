"""Matched recurrent block-group prototypes for ALR Gate 0.

Variants share a single base block ``R_phi``:
- ``B4`` / ``ALR-A`` (``ALRALayerTied``): ``h_{t+1} = h_t + R_phi(h_t)``
- ``B5`` (``ALRLoRARelaxed``): ``h_{t+1} = h_t + R_phi(h_t) + h_t @ A_t @ B_t``
- ``B6`` / ``ALR-B`` (``ALRPhaseConditioned``): ``h_{t+1} = h_t + R_phi(h_t + c_t)`` (index-only ``c_t = MLP(p_t)``)
- ``B7`` / ``ALR-C`` (``ALRStateConditioned``):
    ``s_{t+1} = G_theta(s_t, h_t, p_t)``
    ``h_{t+1} = h_t + R_phi(h_t + W_s(s_{t+1}) + W_p(p_t))``
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn

from .contracts import KVPolicy, MemoryCategory

ResidualMode = Literal["delta", "full"]


@dataclass
class ALRConfig:
    """Configuration shared across B4/B5/B6/B7 recurrent block-group variants."""

    hidden_size: int
    num_iterations: int = 4
    max_iterations: int = 8
    state_dim: int = 16
    phase_dim: int = 16
    lora_rank: int | None = None
    phase_mlp_hidden: int | None = None
    kv_policy: KVPolicy = "shared_1x"
    memory_category: MemoryCategory = "within_token_A"
    persist_state: bool = False
    residual_mode: ResidualMode = "delta"
    max_abs_value: float = 1e4
    guard_overflow: bool = True
    seed: int = 42

    def __post_init__(self) -> None:
        if self.hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {self.hidden_size}")
        if self.num_iterations <= 0:
            raise ValueError(f"num_iterations must be positive, got {self.num_iterations}")
        if self.max_iterations < self.num_iterations:
            raise ValueError(
                f"max_iterations ({self.max_iterations}) < num_iterations ({self.num_iterations})"
            )
        if self.state_dim <= 0 or self.state_dim >= self.hidden_size:
            raise ValueError(
                f"state_dim must satisfy 0 < state_dim < hidden_size ({self.hidden_size}), got {self.state_dim}"
            )
        if self.phase_dim <= 0:
            raise ValueError(f"phase_dim must be positive, got {self.phase_dim}")
        if self.kv_policy not in ("shared_1x", "per_iter_Tx"):
            raise ValueError(f"Invalid kv_policy: {self.kv_policy}")
        if self.memory_category not in ("within_token_A", "cross_token_B"):
            raise ValueError(f"Invalid memory_category: {self.memory_category}")
        if self.residual_mode not in ("delta", "full"):
            raise ValueError(f"Invalid residual_mode: {self.residual_mode}")
        if self.max_abs_value <= 0:
            raise ValueError(f"max_abs_value must be positive, got {self.max_abs_value}")
        if self.persist_state and self.memory_category == "within_token_A":
            self.memory_category = "cross_token_B"


def _guard_tensor(
    tensor: torch.Tensor,
    name: str,
    max_abs_value: float,
    guard_overflow: bool = True,
) -> torch.Tensor:
    """Reject NaN/Inf and optionally clamp extreme finite values."""
    if not torch.isfinite(tensor).all():
        n_nan = int(torch.isnan(tensor).sum().item())
        n_inf = int(torch.isinf(tensor).sum().item())
        raise FloatingPointError(
            f"Non-finite values detected in {name}: nan={n_nan}, inf={n_inf}"
        )
    if guard_overflow:
        tensor = tensor.clamp(min=-max_abs_value, max=max_abs_value)
    return tensor


def count_parameters(module: nn.Module, *, trainable_only: bool = False) -> int:
    """Count unique parameters in a module."""
    seen: set[int] = set()
    total = 0
    for param in module.parameters():
        if trainable_only and not param.requires_grad:
            continue
        ptr = param.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        total += param.numel()
    return total


def tensor_storage_bytes(module: nn.Module) -> int:
    """Exact raw byte size of unique parameter and buffer tensors."""
    seen: set[int] = set()
    total = 0
    for tensor in list(module.parameters()) + list(module.buffers()):
        ptr = tensor.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        total += int(tensor.numel() * tensor.element_size())
    return total


def serialized_state_dict_bytes(module: nn.Module) -> int:
    """Exact byte length of torch-serialized state_dict."""
    return len(serialize_module_state(module))


def serialize_module_state(module: nn.Module) -> bytes:
    """Serialize module state_dict deterministically to bytes."""
    buf = io.BytesIO()
    cpu_state = {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
    torch.save(cpu_state, buf)
    return buf.getvalue()


def restore_module_state(module: nn.Module, payload: bytes, *, strict: bool = True) -> None:
    """Restore module state_dict from bytes."""
    buf = io.BytesIO(payload)
    state = torch.load(buf, map_location="cpu", weights_only=True)
    module.load_state_dict(state, strict=strict)


def _alrc_extra_param_count(
    hidden_size: int,
    num_iterations: int,
    state_dim: int,
    phase_dim: int,
) -> int:
    """Exact extra parameter count of B7 (ALR-C) excluding the shared block R_phi."""
    phase_emb = num_iterations * phase_dim
    # G_theta: gate + candidate projections with bias on gate/cand
    proj_h = hidden_size * (2 * state_dim)
    proj_sp = (state_dim + phase_dim) * (2 * state_dim)
    bias_gc = 2 * state_dim
    # Injections W_s (d_s -> H) and W_p (d_p -> H), no bias
    w_s = state_dim * hidden_size
    w_p = phase_dim * hidden_size
    return phase_emb + proj_h + proj_sp + bias_gc + w_s + w_p


def match_extra_param_budget(
    hidden_size: int,
    num_iterations: int,
    state_dim: int,
    phase_dim: int,
) -> dict[str, int]:
    """Choose B5 LoRA rank and B6 phase MLP width to tightly match B7 extra params."""
    target = _alrc_extra_param_count(hidden_size, num_iterations, state_dim, phase_dim)
    # B5: T * 2 * H * r
    denom_lora = 2 * hidden_size * num_iterations
    lora_rank = max(1, int(round(target / denom_lora)))
    b5_params = lora_rank * denom_lora

    # B6: phase_emb (T * d_p) + Linear(d_p, m) + Linear(m, H)
    # params = T*d_p + m*(d_p + 1) + H*m + H
    fixed_b6 = num_iterations * phase_dim + hidden_size
    denom_b6 = phase_dim + 1 + hidden_size
    phase_mlp_hidden = max(1, int(round((target - fixed_b6) / denom_b6)))
    b6_params = fixed_b6 + phase_mlp_hidden * denom_b6

    return {
        "target_b7_extra_params": target,
        "lora_rank": lora_rank,
        "b5_extra_params": b5_params,
        "phase_mlp_hidden": phase_mlp_hidden,
        "b6_extra_params": b6_params,
    }


def estimate_macs_per_token(
    variant: str,
    *,
    hidden_size: int,
    num_iterations: int,
    state_dim: int = 16,
    phase_dim: int = 16,
    lora_rank: int = 8,
    phase_mlp_hidden: int = 64,
    block_macs_per_token: int = 0,
) -> dict[str, int]:
    """Estimate MACs and FLOPs (2 * MACs) per token for a single recurrent group."""
    base_macs = int(block_macs_per_token) * num_iterations
    key = variant.upper()
    if key in ("B4", "ALR-A"):
        extra_macs = 0
    elif key == "B5":
        # h @ A_t (H*r) + (h@A_t) @ B_t (r*H) per iteration
        extra_macs = num_iterations * (2 * hidden_size * lora_rank)
    elif key in ("B6", "ALR-B"):
        # MLP(p_t): d_p * m + m * H per iteration (strictly index-only)
        extra_macs = num_iterations * (phase_dim * phase_mlp_hidden + phase_mlp_hidden * hidden_size)
    elif key in ("B7", "ALR-C", "B8", "ALR-E"):
        # G_theta: H*(2*d_s) + (d_s+d_p)*(2*d_s), W_s: d_s*H, W_p: d_p*H
        per_iter = (
            hidden_size * (2 * state_dim)
            + (state_dim + phase_dim) * (2 * state_dim)
            + state_dim * hidden_size
            + phase_dim * hidden_size
        )
        extra_macs = num_iterations * per_iter
    else:
        raise ValueError(f"Unknown variant: {variant}")

    total_macs = base_macs + extra_macs
    return {
        "base_macs_per_token": base_macs,
        "extra_macs_per_token": extra_macs,
        "total_macs_per_token": total_macs,
        "total_flops_per_token": 2 * total_macs,
    }


class GatedStateTransition(nn.Module):
    """Compact gated state update G_theta: s_{t+1} = (1 - g) * s_t + g * tanh(c)."""

    def __init__(
        self,
        hidden_size: int,
        state_dim: int,
        phase_dim: int,
        *,
        max_abs_value: float = 1e4,
        guard_overflow: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.state_dim = int(state_dim)
        self.phase_dim = int(phase_dim)
        self.max_abs_value = float(max_abs_value)
        self.guard_overflow = bool(guard_overflow)

        self.proj_h = nn.Linear(hidden_size, 2 * state_dim, bias=False)
        self.proj_sp = nn.Linear(state_dim + phase_dim, 2 * state_dim, bias=True)
        self._cached_state: torch.Tensor | None = None

        # Conservative initialization: small update gate starts near zero-bias persistence
        nn.init.normal_(self.proj_h.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.proj_sp.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.proj_sp.bias)

    def initialize(
        self,
        batch_size: int,
        device: torch.device | str,
        dtype: torch.dtype,
        seq_len: int | None = None,
    ) -> torch.Tensor:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if seq_len is None:
            return torch.zeros(batch_size, self.state_dim, device=device, dtype=dtype)
        if seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {seq_len}")
        return torch.zeros(batch_size, seq_len, self.state_dim, device=device, dtype=dtype)

    def update(
        self,
        hidden: torch.Tensor,
        previous_state: torch.Tensor,
        phase: torch.Tensor,
    ) -> torch.Tensor:
        hidden = _guard_tensor(hidden, "hidden", self.max_abs_value, self.guard_overflow)
        previous_state = _guard_tensor(
            previous_state, "previous_state", self.max_abs_value, self.guard_overflow
        )
        phase = _guard_tensor(phase, "phase", self.max_abs_value, self.guard_overflow)

        if phase.ndim == 1:
            phase_b = phase.view(*([1] * (hidden.ndim - 1)), -1).expand(
                *hidden.shape[:-1], self.phase_dim
            )
        elif phase.shape[:-1] == hidden.shape[:-1]:
            phase_b = phase
        else:
            raise ValueError(
                f"Incompatible phase shape {tuple(phase.shape)} for hidden {tuple(hidden.shape)}"
            )

        if previous_state.shape != (*hidden.shape[:-1], self.state_dim):
            raise ValueError(
                f"Incompatible previous_state shape {tuple(previous_state.shape)} "
                f"for hidden {tuple(hidden.shape)} and state_dim {self.state_dim}"
            )

        sp = torch.cat([previous_state, phase_b], dim=-1)
        combined = self.proj_h(hidden) + self.proj_sp(sp)
        gate_logits, cand_logits = combined.chunk(2, dim=-1)
        gate = torch.sigmoid(gate_logits)
        cand = torch.tanh(cand_logits)
        next_state = (1.0 - gate) * previous_state + gate * cand
        next_state = _guard_tensor(next_state, "next_state", self.max_abs_value, self.guard_overflow)
        return next_state

    def reset(self) -> None:
        self._cached_state = None


class BaseALRBlockGroup(nn.Module):
    """Base recurrent wrapper over a single shared block R_phi."""

    variant_name: str = "BASE"

    def __init__(self, shared_block: nn.Module, config: ALRConfig) -> None:
        super().__init__()
        self.shared_block = shared_block
        self.config = config
        self._persistent_state: torch.Tensor | None = None
        self._kv_policy: KVPolicy = config.kv_policy
        self._memory_category: MemoryCategory = config.memory_category

    @property
    def kv_policy(self) -> KVPolicy:
        return self._kv_policy

    @property
    def memory_category(self) -> MemoryCategory:
        return self._memory_category

    def maximum_iterations(self) -> int:
        return self.config.max_iterations

    def reset(self) -> None:
        """Clear any persistent cross-token state."""
        self._persistent_state = None

    def initialize_state(
        self,
        batch_size: int,
        seq_len: int | None,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        return None

    def _call_shared_block(
        self,
        hidden_in: torch.Tensor,
        base_hidden: torch.Tensor,
        context: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        if context is not None and "block_fn" in context:
            out = context["block_fn"](hidden_in)
        else:
            out = self.shared_block(hidden_in)
        if isinstance(out, tuple):
            out = out[0]
        if self.config.residual_mode == "delta":
            return base_hidden + out
        return out

    def step(
        self,
        hidden: torch.Tensor,
        state: torch.Tensor | None,
        iteration: int,
        context: dict[str, Any] | None = None,
        phase_override: torch.Tensor | None = None,
        intervention: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        raise NotImplementedError

    def forward_trajectory(
        self,
        hidden: torch.Tensor,
        *,
        num_iterations: int | None = None,
        state: torch.Tensor | None = None,
        context: dict[str, Any] | None = None,
        phase_override: torch.Tensor | None = None,
        intervention: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """Execute recurrent iterations and collect per-iteration trajectories."""
        iters = self.config.num_iterations if num_iterations is None else int(num_iterations)
        if iters <= 0:
            raise ValueError(f"num_iterations must be positive, got {iters}")
        if iters > self.config.max_iterations:
            raise ValueError(
                f"Requested iterations ({iters}) exceeds max_iterations ({self.config.max_iterations})"
            )

        hidden = _guard_tensor(hidden, "input_hidden", self.config.max_abs_value, self.config.guard_overflow)
        if hidden.ndim < 2 or hidden.shape[-1] != self.config.hidden_size:
            raise ValueError(
                f"Expected hidden shape [..., {self.config.hidden_size}], got {tuple(hidden.shape)}"
            )

        if state is None:
            if self.config.persist_state and self._persistent_state is not None:
                cur_state = self._persistent_state
                if (
                    cur_state.ndim != hidden.ndim
                    or cur_state.shape[:-1] != hidden.shape[:-1]
                    or cur_state.device != hidden.device
                    or cur_state.dtype != hidden.dtype
                ):
                    cur_state = self.initialize_state(
                        hidden.shape[0],
                        hidden.shape[1] if hidden.ndim == 3 else None,
                        hidden.device,
                        hidden.dtype,
                    )
            else:
                cur_state = self.initialize_state(
                    hidden.shape[0],
                    hidden.shape[1] if hidden.ndim == 3 else None,
                    hidden.device,
                    hidden.dtype,
                )
        else:
            cur_state = _guard_tensor(
                state, "initial_state", self.config.max_abs_value, self.config.guard_overflow
            )

        h = hidden
        traj_h: list[torch.Tensor] = []
        traj_s: list[torch.Tensor] = []
        for t in range(iters):
            h, cur_state = self.step(
                h,
                cur_state,
                t,
                context=context,
                phase_override=phase_override,
                intervention=intervention,
            )
            h = _guard_tensor(h, f"hidden_step_{t}", self.config.max_abs_value, self.config.guard_overflow)
            traj_h.append(h)
            if cur_state is not None:
                cur_state = _guard_tensor(
                    cur_state, f"state_step_{t}", self.config.max_abs_value, self.config.guard_overflow
                )
                traj_s.append(cur_state)

        if self.config.persist_state and cur_state is not None:
            self._persistent_state = cur_state.detach().clone()
        return h, traj_h, traj_s

    def forward(
        self,
        hidden: torch.Tensor,
        state: torch.Tensor | None = None,
        phase: torch.Tensor | int | None = None,
        context: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        if isinstance(phase, int):
            out, _ = self.step(hidden, state, phase, context=context)
            return out
        out, _, _ = self.forward_trajectory(
            hidden,
            state=state,
            context=context,
            phase_override=phase,
        )
        return out

    def extra_parameter_count(self) -> int:
        return count_parameters(self) - count_parameters(self.shared_block)

    def extra_storage_bytes(self) -> int:
        return tensor_storage_bytes(self) - tensor_storage_bytes(self.shared_block)

    def state_bytes(self, batch_size: int = 1, seq_len: int | None = 1, dtype: torch.dtype = torch.float32) -> int:
        return 0


class ALRALayerTied(BaseALRBlockGroup):
    """B4 / ALR-A: Ordinary layer-tied recurrence h_{t+1} = h_t + R_phi(h_t)."""

    variant_name = "B4"

    def step(
        self,
        hidden: torch.Tensor,
        state: torch.Tensor | None,
        iteration: int,
        context: dict[str, Any] | None = None,
        phase_override: torch.Tensor | None = None,
        intervention: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if iteration < 0 or iteration >= self.config.max_iterations:
            raise ValueError(f"iteration {iteration} out of bounds [0, {self.config.max_iterations})")
        next_h = self._call_shared_block(hidden, hidden, context=context)
        return next_h, None


class ALRLoRARelaxed(BaseALRBlockGroup):
    """B5: Relaxed-Recursive style depth-wise low-rank residual adapter per step."""

    variant_name = "B5"

    def __init__(self, shared_block: nn.Module, config: ALRConfig) -> None:
        super().__init__(shared_block, config)
        matched = match_extra_param_budget(
            config.hidden_size, config.num_iterations, config.state_dim, config.phase_dim
        )
        self.lora_rank = int(config.lora_rank or matched["lora_rank"])
        self.lora_a = nn.ParameterList()
        self.lora_b = nn.ParameterList()
        for _ in range(config.num_iterations):
            a = nn.Parameter(torch.empty(config.hidden_size, self.lora_rank))
            b = nn.Parameter(torch.zeros(self.lora_rank, config.hidden_size))
            nn.init.normal_(a, mean=0.0, std=0.02)
            self.lora_a.append(a)
            self.lora_b.append(b)

    def step(
        self,
        hidden: torch.Tensor,
        state: torch.Tensor | None,
        iteration: int,
        context: dict[str, Any] | None = None,
        phase_override: torch.Tensor | None = None,
        intervention: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if iteration < 0 or iteration >= self.config.max_iterations:
            raise ValueError(f"iteration {iteration} out of bounds [0, {self.config.max_iterations})")
        idx = iteration % len(self.lora_a)
        base_out = self._call_shared_block(hidden, hidden, context=context)
        delta = (hidden @ self.lora_a[idx]) @ self.lora_b[idx]
        return base_out + delta, None


class ALRPhaseConditioned(BaseALRBlockGroup):
    """B6 / ALR-B: Strictly index-only phase conditioning c_t = MLP(p_t)."""

    variant_name = "B6"

    def __init__(self, shared_block: nn.Module, config: ALRConfig) -> None:
        super().__init__(shared_block, config)
        matched = match_extra_param_budget(
            config.hidden_size, config.num_iterations, config.state_dim, config.phase_dim
        )
        self.phase_mlp_hidden = int(config.phase_mlp_hidden or matched["phase_mlp_hidden"])
        self.phase_emb = nn.Embedding(config.num_iterations, config.phase_dim)
        self.phase_mlp = nn.Sequential(
            nn.Linear(config.phase_dim, self.phase_mlp_hidden, bias=True),
            nn.GELU(),
            nn.Linear(self.phase_mlp_hidden, config.hidden_size, bias=True),
        )
        nn.init.normal_(self.phase_emb.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.phase_mlp[-1].weight)
        nn.init.zeros_(self.phase_mlp[-1].bias)

    def _get_phase(
        self,
        iteration: int,
        device: torch.device,
        dtype: torch.dtype,
        phase_override: torch.Tensor | None = None,
        intervention: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        if phase_override is not None:
            return phase_override.to(device=device, dtype=dtype)
        idx = iteration % self.config.num_iterations
        if intervention and intervention.get("random_phase"):
            gen = intervention.get("generator")
            idx = int(torch.randint(0, self.config.num_iterations, (1,), generator=gen).item())
        t_idx = torch.tensor(idx, device=device, dtype=torch.long)
        return self.phase_emb(t_idx).to(dtype=dtype)

    def step(
        self,
        hidden: torch.Tensor,
        state: torch.Tensor | None,
        iteration: int,
        context: dict[str, Any] | None = None,
        phase_override: torch.Tensor | None = None,
        intervention: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if iteration < 0 or iteration >= self.config.max_iterations:
            raise ValueError(f"iteration {iteration} out of bounds [0, {self.config.max_iterations})")
        p_t = self._get_phase(iteration, hidden.device, hidden.dtype, phase_override, intervention)
        c_t = self.phase_mlp(p_t)
        c_t = c_t.view(*([1] * (hidden.ndim - 1)), -1)
        hidden_in = hidden + c_t
        next_h = self._call_shared_block(hidden_in, hidden, context=context)
        return next_h, None


class ALRStateConditioned(BaseALRBlockGroup):
    """B7 / ALR-C: Compact task-dependent latent state s_{t+1} = G_theta(s_t, h_t, p_t)."""

    variant_name = "B7"

    def __init__(self, shared_block: nn.Module, config: ALRConfig) -> None:
        super().__init__(shared_block, config)
        self.phase_emb = nn.Embedding(config.num_iterations, config.phase_dim)
        self.transition = GatedStateTransition(
            config.hidden_size,
            config.state_dim,
            config.phase_dim,
            max_abs_value=config.max_abs_value,
            guard_overflow=config.guard_overflow,
        )
        self.state_inject = nn.Linear(config.state_dim, config.hidden_size, bias=False)
        self.phase_inject = nn.Linear(config.phase_dim, config.hidden_size, bias=False)

        nn.init.normal_(self.phase_emb.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.state_inject.weight)
        nn.init.zeros_(self.phase_inject.weight)

    def initialize_state(
        self,
        batch_size: int,
        seq_len: int | None,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return self.transition.initialize(batch_size, device, dtype, seq_len=seq_len)

    def reset(self) -> None:
        super().reset()
        self.transition.reset()

    def state_bytes(
        self,
        batch_size: int = 1,
        seq_len: int | None = 1,
        dtype: torch.dtype = torch.float32,
    ) -> int:
        elem_size = torch.tensor([], dtype=dtype).element_size()
        tokens = 1 if seq_len is None else seq_len
        return int(batch_size * tokens * self.config.state_dim * elem_size)

    def _get_phase(
        self,
        iteration: int,
        device: torch.device,
        dtype: torch.dtype,
        phase_override: torch.Tensor | None = None,
        intervention: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        if phase_override is not None:
            return phase_override.to(device=device, dtype=dtype)
        idx = iteration % self.config.num_iterations
        if intervention and intervention.get("random_phase"):
            gen = intervention.get("generator")
            idx = int(torch.randint(0, self.config.num_iterations, (1,), generator=gen).item())
        t_idx = torch.tensor(idx, device=device, dtype=torch.long)
        return self.phase_emb(t_idx).to(dtype=dtype)

    def step(
        self,
        hidden: torch.Tensor,
        state: torch.Tensor | None,
        iteration: int,
        context: dict[str, Any] | None = None,
        phase_override: torch.Tensor | None = None,
        intervention: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if iteration < 0 or iteration >= self.config.max_iterations:
            raise ValueError(f"iteration {iteration} out of bounds [0, {self.config.max_iterations})")
        if state is None:
            state = self.initialize_state(
                hidden.shape[0],
                hidden.shape[1] if hidden.ndim == 3 else None,
                hidden.device,
                hidden.dtype,
            )

        p_t = self._get_phase(iteration, hidden.device, hidden.dtype, phase_override, intervention)
        next_state = self.transition.update(hidden, state, p_t)

        # Optional state-intervention probes
        used_state = next_state
        if intervention:
            if intervention.get("zero_state"):
                used_state = torch.zeros_like(next_state)
            elif intervention.get("override_state_seq") is not None:
                seq = intervention["override_state_seq"]
                used_state = seq[iteration % len(seq)].to(device=hidden.device, dtype=hidden.dtype)
            elif intervention.get("shuffle_state_batch") and next_state.shape[0] > 1:
                used_state = torch.roll(next_state, shifts=1, dims=0)

        p_b = p_t.view(*([1] * (hidden.ndim - 1)), -1)
        hidden_in = hidden + self.state_inject(used_state) + self.phase_inject(p_b)
        next_h = self._call_shared_block(hidden_in, hidden, context=context)
        return next_h, next_state
