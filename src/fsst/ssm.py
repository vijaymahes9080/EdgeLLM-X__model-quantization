"""Pure-PyTorch CPU-compatible selective SSM and linear-attention baselines."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load as safetensors_load
from safetensors.torch import save as safetensors_save

_MAGIC = b"FSST"
_VERSION = 1


def _pack_module_bytes(config: dict[str, Any], state_dict: dict[str, torch.Tensor]) -> bytes:
    """Serialize config JSON and tensors via safetensors without pickle."""
    header_bytes = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    contiguous_tensors = {k: v.detach().contiguous().cpu() for k, v in state_dict.items()}
    payload = safetensors_save(contiguous_tensors)
    return _MAGIC + struct.pack(">II", _VERSION, len(header_bytes)) + header_bytes + payload


def _unpack_module_bytes(data: bytes) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Deserialize config JSON and tensors written by ``_pack_module_bytes``."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"Expected bytes payload, got {type(data).__name__}.")
    raw = bytes(data)
    min_len = len(_MAGIC) + 8
    if len(raw) < min_len or raw[:4] != _MAGIC:
        raise ValueError("Invalid FSST serialized header magic or truncated payload.")
    version, header_len = struct.unpack(">II", raw[4:12])
    if version != _VERSION:
        raise ValueError(f"Unsupported FSST serialization version: {version}.")
    header_end = 12 + header_len
    if len(raw) < header_end:
        raise ValueError("Truncated FSST serialization config header.")
    config = json.loads(raw[12:header_end].decode("utf-8"))
    if not isinstance(config, dict):
        raise ValueError("FSST serialized config must be a JSON object.")
    tensors = safetensors_load(raw[header_end:])
    return config, tensors


def _infer_tensor_dtype(tensors: dict[str, torch.Tensor]) -> torch.dtype | None:
    """Infer floating-point parameter dtype from serialized tensors."""
    for tensor in tensors.values():
        if tensor.is_floating_point():
            return tensor.dtype
    return None


def _strict_unit_bounds(dtype: torch.dtype, a_min: float, a_max: float) -> tuple[float, float]:
    """Clamp ``(a_min, a_max)`` to values strictly inside ``(0, 1)`` for ``dtype``."""
    one = torch.tensor(1.0, dtype=dtype)
    zero = torch.tensor(0.0, dtype=dtype)
    max_lt_one = float(torch.nextafter(one, zero).item())
    min_gt_zero = float(torch.finfo(dtype).tiny)
    return max(a_min, min_gt_zero), min(a_max, max_lt_one)


def _validate_finite(tensor: torch.Tensor, name: str) -> None:
    if not torch.isfinite(tensor).all():
        raise ValueError(f"Non-finite values (NaN/Inf) detected in {name}.")


def kv_cache_bytes_per_token(
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
) -> int:
    """Return exact per-layer KV-cache bytes consumed per token."""
    element_size = torch.empty((), dtype=dtype).element_size()
    return 2 * int(num_kv_heads) * int(head_dim) * element_size


def breakeven_context_length(
    persistent_state_bytes: int,
    kv_bytes_per_token: int,
) -> float:
    """Return context length T* where persistent state equals GQA KV cache."""
    if kv_bytes_per_token <= 0:
        raise ValueError("kv_bytes_per_token must be positive.")
    return float(persistent_state_bytes) / float(kv_bytes_per_token)


@dataclass(frozen=True)
class SSMState:
    """Persistent recurrent and causal-conv state for ``SelectiveSSMTransplant``."""

    ssm_state: torch.Tensor  # (B, d_inner, d_state)
    conv_state: torch.Tensor  # (B, d_inner, d_conv)

    def clone(self) -> SSMState:
        return SSMState(
            ssm_state=self.ssm_state.clone(),
            conv_state=self.conv_state.clone(),
        )

    def detach(self) -> SSMState:
        return SSMState(
            ssm_state=self.ssm_state.detach(),
            conv_state=self.conv_state.detach(),
        )

    def nbytes(self) -> int:
        return (
            self.ssm_state.numel() * self.ssm_state.element_size()
            + self.conv_state.numel() * self.conv_state.element_size()
        )


@dataclass(frozen=True)
class LinearAttentionState:
    """Persistent causal running KV state for ``LinearAttentionBaseline``."""

    kv_state: torch.Tensor  # (B, num_heads, key_dim, value_dim)
    k_sum: torch.Tensor  # (B, num_heads, key_dim)

    def clone(self) -> LinearAttentionState:
        return LinearAttentionState(
            kv_state=self.kv_state.clone(),
            k_sum=self.k_sum.clone(),
        )

    def detach(self) -> LinearAttentionState:
        return LinearAttentionState(
            kv_state=self.kv_state.detach(),
            k_sum=self.k_sum.detach(),
        )

    def nbytes(self) -> int:
        return (
            self.kv_state.numel() * self.kv_state.element_size()
            + self.k_sum.numel() * self.k_sum.element_size()
        )


class SelectiveSSMTransplant(nn.Module):
    """Pure-PyTorch selective diagonal state-space block.

    Recurrence (diagonal state, broadcast input/output projections B/C):
        s_t = a_t * s_{t-1} + b_t * u_t
        y_t = sum_n (c_t * s_t) + d * u_t
    with explicit stability clamp ``a_t in [a_min, a_max]`` inside ``(0, 1)``.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        d_inner: int | None = None,
        dt_rank: int | None = None,
        a_min: float = 1e-6,
        a_max: float = 1.0 - 1e-6,
        dt_max: float = 1.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if d_model <= 0 or d_state <= 0 or d_conv <= 0:
            raise ValueError("d_model, d_state, and d_conv must be positive integers.")
        if not (0.0 < a_min < a_max < 1.0):
            raise ValueError("Stability bounds must satisfy 0 < a_min < a_max < 1.")
        if dt_max <= 0.0:
            raise ValueError("dt_max must be positive.")

        self.d_model = int(d_model)
        self.d_inner = int(d_inner if d_inner is not None else d_model)
        self.d_state = int(d_state)
        self.d_conv = int(d_conv)
        self.dt_rank = int(dt_rank if dt_rank is not None else max(1, math.ceil(d_model / 16)))
        self.a_min = float(a_min)
        self.a_max = float(a_max)
        self.dt_max = float(dt_max)
        self.bias = bool(bias)

        self.in_proj = nn.Linear(self.d_model, self.d_inner, bias=self.bias)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=self.d_conv,
            groups=self.d_inner,
            bias=True,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * self.d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # Deterministic S4D-style positive diagonal decay rates: A = -exp(A_log) < 0.
        a_init = torch.arange(1, self.d_state + 1, dtype=torch.float32)
        a_init = a_init.unsqueeze(0).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(a_init))
        self.D = nn.Parameter(torch.ones(self.d_inner, dtype=torch.float32))
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=self.bias)

        self._init_parameters()
        self._internal_state: SSMState | None = None

    def _init_parameters(self) -> None:
        # Small positive dt bias so initial decay a_t stays comfortably in (0, 1).
        nn.init.normal_(self.dt_proj.weight, std=0.02)
        nn.init.constant_(self.dt_proj.bias, -2.0)

    def get_config(self) -> dict[str, Any]:
        return {
            "arch": "SelectiveSSMTransplant",
            "d_model": self.d_model,
            "d_inner": self.d_inner,
            "d_state": self.d_state,
            "d_conv": self.d_conv,
            "dt_rank": self.dt_rank,
            "a_min": self.a_min,
            "a_max": self.a_max,
            "dt_max": self.dt_max,
            "bias": self.bias,
        }

    def init_state(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> SSMState:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        target_device = self.A_log.device if device is None else torch.device(device)
        target_dtype = self.A_log.dtype if dtype is None else dtype
        ssm_state = torch.zeros(
            (batch_size, self.d_inner, self.d_state),
            device=target_device,
            dtype=target_dtype,
        )
        conv_state = torch.zeros(
            (batch_size, self.d_inner, self.d_conv),
            device=target_device,
            dtype=target_dtype,
        )
        return SSMState(ssm_state=ssm_state, conv_state=conv_state)

    def reset(self) -> None:
        """Clear any cached internal state."""
        self._internal_state = None

    def _validate_state(self, state: SSMState, batch_size: int) -> None:
        if not isinstance(state, SSMState):
            raise TypeError(f"Expected SSMState, got {type(state).__name__}.")
        expected_ssm = (batch_size, self.d_inner, self.d_state)
        expected_conv = (batch_size, self.d_inner, self.d_conv)
        if tuple(state.ssm_state.shape) != expected_ssm:
            raise ValueError(
                f"Invalid ssm_state shape {tuple(state.ssm_state.shape)}, expected {expected_ssm}."
            )
        if tuple(state.conv_state.shape) != expected_conv:
            raise ValueError(
                f"Invalid conv_state shape {tuple(state.conv_state.shape)}, expected {expected_conv}."
            )
        _validate_finite(state.ssm_state, "state.ssm_state")
        _validate_finite(state.conv_state, "state.conv_state")

    def _compute_a_b_c(
        self,
        u: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute bounded selective parameters ``(a_t, b_t, c_t)`` from ``u``."""
        proj = self.x_proj(u)
        dt_raw, b_raw, c_raw = torch.split(
            proj,
            [self.dt_rank, self.d_state, self.d_state],
            dim=-1,
        )
        dt = F.softplus(self.dt_proj(dt_raw)).clamp(min=1e-5, max=self.dt_max)
        # Compute decay in float32 for numerical stability, then clamp within
        # strict representable (0, 1) bounds for u.dtype before casting back.
        work_dtype = torch.float32 if u.dtype in (torch.float16, torch.bfloat16) else u.dtype
        neg_a = -torch.exp(self.A_log.to(work_dtype).clamp(max=10.0))
        a = torch.exp(dt.to(work_dtype).unsqueeze(-1) * neg_a)
        eff_min, eff_max = _strict_unit_bounds(u.dtype, self.a_min, self.a_max)
        a = a.clamp(min=eff_min, max=eff_max).to(u.dtype)
        b = dt.unsqueeze(-1) * b_raw.unsqueeze(-2)
        return a, b, c_raw

    def forward_sequence_with_stats(
        self,
        x: torch.Tensor,
        state: SSMState | None = None,
    ) -> tuple[torch.Tensor, SSMState, dict[str, torch.Tensor]]:
        """Process ``x`` of shape ``(B, T, D)`` causally and return outputs, state, and stats."""
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (B, T, D), got shape {tuple(x.shape)}.")
        batch_size, seq_len, d_model = x.shape
        if d_model != self.d_model:
            raise ValueError(f"Expected last dim {self.d_model}, got {d_model}.")
        _validate_finite(x, "input x")

        if state is None:
            cur_state = self.init_state(batch_size, device=x.device, dtype=x.dtype)
        else:
            self._validate_state(state, batch_size)
            cur_state = state

        if seq_len == 0:
            empty_out = x.new_empty((batch_size, 0, self.d_model))
            stats = {
                "max_a": x.new_zeros(()),
                "mean_a": x.new_zeros(()),
                "state_rms": torch.sqrt(cur_state.ssm_state.pow(2).mean() + 1e-12),
            }
            return empty_out, cur_state.clone(), stats

        x_in = self.in_proj(x)  # (B, T, d_inner)
        x_in_t = x_in.transpose(1, 2)  # (B, d_inner, T)
        if self.d_conv > 1:
            prefix = cur_state.conv_state[:, :, 1:].to(device=x.device, dtype=x.dtype)
            padded = torch.cat([prefix, x_in_t], dim=-1)
            new_conv_state = padded[:, :, -self.d_conv :].contiguous()
        else:
            padded = x_in_t
            new_conv_state = x_in_t[:, :, -1:].contiguous()

        conv_out = F.conv1d(
            padded,
            self.conv1d.weight.to(x.dtype),
            self.conv1d.bias.to(x.dtype) if self.conv1d.bias is not None else None,
            groups=self.d_inner,
        ).transpose(1, 2)  # (B, T, d_inner)
        u = F.silu(conv_out)

        a_all, b_all, c_all = self._compute_a_b_c(u)
        bu_all = b_all * u.unsqueeze(-1)  # (B, T, d_inner, d_state)

        s = cur_state.ssm_state.to(device=x.device, dtype=x.dtype)
        d_skip = self.D.to(x.dtype).view(1, self.d_inner)

        ys: list[torch.Tensor] = []
        for t in range(seq_len):
            s = a_all[:, t] * s + bu_all[:, t]
            y_t = (c_all[:, t].unsqueeze(1) * s).sum(dim=-1) + d_skip * u[:, t]
            ys.append(y_t)

        y_seq = torch.stack(ys, dim=1)
        out = self.out_proj(y_seq)

        _validate_finite(out, "SSM output")
        _validate_finite(s, "SSM final state")

        new_state = SSMState(ssm_state=s, conv_state=new_conv_state)
        stats = {
            "max_a": a_all.max(),
            "mean_a": a_all.mean(),
            "state_rms": torch.sqrt(s.pow(2).mean() + 1e-12),
        }
        return out, new_state, stats

    def forward_sequence(
        self,
        x: torch.Tensor,
        state: SSMState | None = None,
    ) -> tuple[torch.Tensor, SSMState]:
        """Process ``x`` of shape ``(B, T, D)`` causally and return ``(y, new_state)``."""
        out, new_state, _ = self.forward_sequence_with_stats(x, state=state)
        return out, new_state

    def decode_step(
        self,
        x_t: torch.Tensor,
        state: SSMState,
    ) -> tuple[torch.Tensor, SSMState]:
        """Incrementally advance one token ``(B, D)`` or ``(B, 1, D)``."""
        squeeze_time = False
        if x_t.ndim == 2:
            x_step = x_t
            squeeze_time = True
        elif x_t.ndim == 3 and x_t.shape[1] == 1:
            x_step = x_t[:, 0, :]
        else:
            raise ValueError(
                f"Expected 2D (B, D) or 3D (B, 1, D) input, got shape {tuple(x_t.shape)}."
            )
        batch_size, d_model = x_step.shape
        if d_model != self.d_model:
            raise ValueError(f"Expected last dim {self.d_model}, got {d_model}.")
        _validate_finite(x_step, "decode input x_t")
        self._validate_state(state, batch_size)

        x_in = self.in_proj(x_step)  # (B, d_inner)
        if self.d_conv > 1:
            prev = state.conv_state[:, :, 1:].to(device=x_step.device, dtype=x_step.dtype)
            new_conv_state = torch.cat([prev, x_in.unsqueeze(-1)], dim=-1)
        else:
            new_conv_state = x_in.unsqueeze(-1)

        weight = self.conv1d.weight.squeeze(1).to(x_step.dtype)  # (d_inner, d_conv)
        conv_out = (new_conv_state * weight.unsqueeze(0)).sum(dim=-1)
        if self.conv1d.bias is not None:
            conv_out = conv_out + self.conv1d.bias.to(x_step.dtype).unsqueeze(0)
        u_t = F.silu(conv_out)

        a_t, b_t, c_t = self._compute_a_b_c(u_t)
        s_prev = state.ssm_state.to(device=x_step.device, dtype=x_step.dtype)
        s_new = a_t * s_prev + b_t * u_t.unsqueeze(-1)
        d_skip = self.D.to(x_step.dtype).view(1, self.d_inner)
        y_t = (c_t.unsqueeze(1) * s_new).sum(dim=-1) + d_skip * u_t
        out = self.out_proj(y_t)

        _validate_finite(out, "SSM decode output")
        _validate_finite(s_new, "SSM decode state")

        new_state = SSMState(ssm_state=s_new, conv_state=new_conv_state)
        if not squeeze_time:
            out = out.unsqueeze(1)
        return out, new_state

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_sequence(x, state=None)
        return out

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def state_bytes(
        self,
        batch_size: int = 1,
        *,
        dtype: torch.dtype | None = None,
    ) -> int:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        target_dtype = self.A_log.dtype if dtype is None else dtype
        elem_size = torch.empty((), dtype=target_dtype).element_size()
        ssm_elems = batch_size * self.d_inner * self.d_state
        conv_elems = batch_size * self.d_inner * self.d_conv
        return (ssm_elems + conv_elems) * elem_size

    def serialize_bytes(self) -> bytes:
        return _pack_module_bytes(self.get_config(), self.state_dict())

    def serialized_bytes(self) -> int:
        return len(self.serialize_bytes())

    @classmethod
    def from_serialized_bytes(
        cls,
        data: bytes,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> SelectiveSSMTransplant:
        config, tensors = _unpack_module_bytes(data)
        if config.get("arch") != "SelectiveSSMTransplant":
            raise ValueError(f"Unexpected architecture in serialized bytes: {config.get('arch')}.")
        model = cls(
            d_model=config["d_model"],
            d_state=config["d_state"],
            d_conv=config["d_conv"],
            d_inner=config["d_inner"],
            dt_rank=config["dt_rank"],
            a_min=config["a_min"],
            a_max=config["a_max"],
            dt_max=config["dt_max"],
            bias=config["bias"],
        )
        target_dtype = _infer_tensor_dtype(tensors) if dtype is None else dtype
        if device is not None or target_dtype is not None:
            model = model.to(device=device, dtype=target_dtype)
        model.load_state_dict(tensors, strict=True)
        return model


class LinearAttentionBaseline(nn.Module):
    """Causal linear-attention baseline (``B3``) with O(1) running KV state.

    Uses positive feature map ``phi(x) = elu(x) + 1.0``:
        S_t = S_{t-1} + k_t^T v_t
        z_t = z_{t-1} + k_t
        y_t = (q_t @ S_t) / (q_t @ z_t + eps)
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_inner: int | None = None,
        num_heads: int = 1,
        eps: float = 1e-6,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if d_model <= 0 or d_state <= 0 or num_heads <= 0:
            raise ValueError("d_model, d_state, and num_heads must be positive.")
        inner = int(d_inner if d_inner is not None else d_model)
        if inner % num_heads != 0:
            raise ValueError(f"d_inner ({inner}) must be divisible by num_heads ({num_heads}).")
        if eps <= 0.0:
            raise ValueError("eps must be positive.")

        self.d_model = int(d_model)
        self.d_inner = inner
        self.d_state = int(d_state)
        self.num_heads = int(num_heads)
        self.head_v_dim = inner // num_heads
        self.eps = float(eps)
        self.bias = bool(bias)

        self.q_proj = nn.Linear(self.d_model, self.num_heads * self.d_state, bias=self.bias)
        self.k_proj = nn.Linear(self.d_model, self.num_heads * self.d_state, bias=self.bias)
        self.v_proj = nn.Linear(self.d_model, self.d_inner, bias=self.bias)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=self.bias)

        self._internal_state: LinearAttentionState | None = None

    def get_config(self) -> dict[str, Any]:
        return {
            "arch": "LinearAttentionBaseline",
            "d_model": self.d_model,
            "d_inner": self.d_inner,
            "d_state": self.d_state,
            "num_heads": self.num_heads,
            "eps": self.eps,
            "bias": self.bias,
        }

    def init_state(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> LinearAttentionState:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        target_device = self.q_proj.weight.device if device is None else torch.device(device)
        target_dtype = self.q_proj.weight.dtype if dtype is None else dtype
        kv_state = torch.zeros(
            (batch_size, self.num_heads, self.d_state, self.head_v_dim),
            device=target_device,
            dtype=target_dtype,
        )
        k_sum = torch.zeros(
            (batch_size, self.num_heads, self.d_state),
            device=target_device,
            dtype=target_dtype,
        )
        return LinearAttentionState(kv_state=kv_state, k_sum=k_sum)

    def reset(self) -> None:
        self._internal_state = None

    def _validate_state(self, state: LinearAttentionState, batch_size: int) -> None:
        if not isinstance(state, LinearAttentionState):
            raise TypeError(f"Expected LinearAttentionState, got {type(state).__name__}.")
        expected_kv = (batch_size, self.num_heads, self.d_state, self.head_v_dim)
        expected_ks = (batch_size, self.num_heads, self.d_state)
        if tuple(state.kv_state.shape) != expected_kv:
            raise ValueError(
                f"Invalid kv_state shape {tuple(state.kv_state.shape)}, expected {expected_kv}."
            )
        if tuple(state.k_sum.shape) != expected_ks:
            raise ValueError(
                f"Invalid k_sum shape {tuple(state.k_sum.shape)}, expected {expected_ks}."
            )
        _validate_finite(state.kv_state, "state.kv_state")
        _validate_finite(state.k_sum, "state.k_sum")

    @staticmethod
    def _feature_map(x: torch.Tensor) -> torch.Tensor:
        return F.elu(x) + 1.0

    def forward_sequence(
        self,
        x: torch.Tensor,
        state: LinearAttentionState | None = None,
    ) -> tuple[torch.Tensor, LinearAttentionState]:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (B, T, D), got shape {tuple(x.shape)}.")
        batch_size, seq_len, d_model = x.shape
        if d_model != self.d_model:
            raise ValueError(f"Expected last dim {self.d_model}, got {d_model}.")
        _validate_finite(x, "input x")

        if state is None:
            cur_state = self.init_state(batch_size, device=x.device, dtype=x.dtype)
        else:
            self._validate_state(state, batch_size)
            cur_state = state

        if seq_len == 0:
            return x.new_empty((batch_size, 0, self.d_model)), cur_state.clone()

        q = self._feature_map(self.q_proj(x)).view(batch_size, seq_len, self.num_heads, self.d_state)
        k = self._feature_map(self.k_proj(x)).view(batch_size, seq_len, self.num_heads, self.d_state)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_v_dim)

        kv = cur_state.kv_state.to(device=x.device, dtype=x.dtype)
        z = cur_state.k_sum.to(device=x.device, dtype=x.dtype)

        ys: list[torch.Tensor] = []
        for t in range(seq_len):
            qt = q[:, t]  # (B, H, K)
            kt = k[:, t]  # (B, H, K)
            vt = v[:, t]  # (B, H, V)
            kv = kv + kt.unsqueeze(-1) * vt.unsqueeze(-2)
            z = z + kt
            num = torch.einsum("bhk,bhkv->bhv", qt, kv)
            den = (qt * z).sum(dim=-1, keepdim=True).clamp(min=self.eps)
            ys.append((num / den).reshape(batch_size, self.d_inner))

        y_seq = torch.stack(ys, dim=1)
        out = self.out_proj(y_seq)

        _validate_finite(out, "LinearAttention output")
        _validate_finite(kv, "LinearAttention final kv_state")
        _validate_finite(z, "LinearAttention final k_sum")

        return out, LinearAttentionState(kv_state=kv, k_sum=z)

    def decode_step(
        self,
        x_t: torch.Tensor,
        state: LinearAttentionState,
    ) -> tuple[torch.Tensor, LinearAttentionState]:
        squeeze_time = False
        if x_t.ndim == 2:
            x_step = x_t
            squeeze_time = True
        elif x_t.ndim == 3 and x_t.shape[1] == 1:
            x_step = x_t[:, 0, :]
        else:
            raise ValueError(
                f"Expected 2D (B, D) or 3D (B, 1, D) input, got shape {tuple(x_t.shape)}."
            )
        batch_size, d_model = x_step.shape
        if d_model != self.d_model:
            raise ValueError(f"Expected last dim {self.d_model}, got {d_model}.")
        _validate_finite(x_step, "decode input x_t")
        self._validate_state(state, batch_size)

        qt = self._feature_map(self.q_proj(x_step)).view(batch_size, self.num_heads, self.d_state)
        kt = self._feature_map(self.k_proj(x_step)).view(batch_size, self.num_heads, self.d_state)
        vt = self.v_proj(x_step).view(batch_size, self.num_heads, self.head_v_dim)

        kv = state.kv_state.to(device=x_step.device, dtype=x_step.dtype) + kt.unsqueeze(-1) * vt.unsqueeze(-2)
        z = state.k_sum.to(device=x_step.device, dtype=x_step.dtype) + kt
        num = torch.einsum("bhk,bhkv->bhv", qt, kv)
        den = (qt * z).sum(dim=-1, keepdim=True).clamp(min=self.eps)
        y_t = (num / den).reshape(batch_size, self.d_inner)
        out = self.out_proj(y_t)

        _validate_finite(out, "LinearAttention decode output")
        _validate_finite(kv, "LinearAttention decode kv_state")
        _validate_finite(z, "LinearAttention decode k_sum")

        if not squeeze_time:
            out = out.unsqueeze(1)
        return out, LinearAttentionState(kv_state=kv, k_sum=z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_sequence(x, state=None)
        return out

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def state_bytes(
        self,
        batch_size: int = 1,
        *,
        dtype: torch.dtype | None = None,
    ) -> int:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        target_dtype = self.q_proj.weight.dtype if dtype is None else dtype
        elem_size = torch.empty((), dtype=target_dtype).element_size()
        kv_elems = batch_size * self.num_heads * self.d_state * self.head_v_dim
        ks_elems = batch_size * self.num_heads * self.d_state
        return (kv_elems + ks_elems) * elem_size

    def serialize_bytes(self) -> bytes:
        return _pack_module_bytes(self.get_config(), self.state_dict())

    def serialized_bytes(self) -> int:
        return len(self.serialize_bytes())

    @classmethod
    def from_serialized_bytes(
        cls,
        data: bytes,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> LinearAttentionBaseline:
        config, tensors = _unpack_module_bytes(data)
        if config.get("arch") != "LinearAttentionBaseline":
            raise ValueError(f"Unexpected architecture in serialized bytes: {config.get('arch')}.")
        model = cls(
            d_model=config["d_model"],
            d_state=config["d_state"],
            d_inner=config["d_inner"],
            num_heads=config["num_heads"],
            eps=config["eps"],
            bias=config["bias"],
        )
        target_dtype = _infer_tensor_dtype(tensors) if dtype is None else dtype
        if device is not None or target_dtype is not None:
            model = model.to(device=device, dtype=target_dtype)
        model.load_state_dict(tensors, strict=True)
        return model
