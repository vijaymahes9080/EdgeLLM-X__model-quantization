"""Minimal typed contracts and data structures for AMCC Gate 0."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import torch
import torch.nn as nn


@dataclass
class CoordinateBasis:
    """Orthonormal encoding/decoding coordinate basis (E in R^{r x d}, D = E^T).

    Attributes:
        encoder: Tensor of shape ``(r, d)`` with orthonormal rows (``E E^T = I_r``).
        method: Selection method identifier (e.g. ``"identity"``, ``"B1"``, ``"B3"``, ``"B5"``, ``"Neg"``).
        input_dim: Original residual width ``d``.
        width: Retained residual width ``r``.
        seed: Optional RNG seed used for stochastic methods or controls.
        metadata: Additional diagnostic metadata (JSON-serializable values).
    """

    encoder: torch.Tensor
    method: str
    input_dim: int
    width: int
    seed: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.encoder.ndim != 2:
            raise ValueError(f"encoder must be 2D (r, d), got shape {tuple(self.encoder.shape)}")
        r, d = self.encoder.shape
        if r <= 0 or d <= 0:
            raise ValueError(f"Invalid basis dimensions: r={r}, d={d}")
        if r > d:
            raise ValueError(f"Retained width r={r} cannot exceed input_dim d={d}")
        if r != self.width or d != self.input_dim:
            raise ValueError(
                f"Basis shape {(r, d)} does not match width={self.width}, input_dim={self.input_dim}"
            )

    @property
    def decoder(self) -> torch.Tensor:
        """Return ``D = E^T`` of shape ``(d, r)``."""
        return self.encoder.t().contiguous()

    def byte_count(self) -> int:
        """Exact serialized byte count of the encoder tensor."""
        return self.encoder.numel() * self.encoder.element_size()

    def orthogonality_error(self) -> float:
        """Max absolute deviation ``max |E E^T - I_r|`` in FP32."""
        e = self.encoder.to(torch.float32)
        eye = torch.eye(self.width, dtype=torch.float32, device=e.device)
        return float((e @ e.t() - eye).abs().max().item())

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Project ``x`` from ``(..., d)`` to ``(..., r)``."""
        return torch.matmul(x, self.encoder.to(device=x.device, dtype=x.dtype).t())

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct ``z`` from ``(..., r)`` to ``(..., d)``."""
        return torch.matmul(z, self.encoder.to(device=z.device, dtype=z.dtype))

    def save(self, path: str | Path) -> int:
        """Serialize basis to disk and return exact encoder tensor bytes."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "encoder": self.encoder.detach().cpu(),
            "method": self.method,
            "input_dim": self.input_dim,
            "width": self.width,
            "seed": self.seed,
            "metadata": self.metadata,
        }
        torch.save(payload, target)
        return self.byte_count()

    @classmethod
    def load(cls, path: str | Path) -> "CoordinateBasis":
        """Load a previously serialized ``CoordinateBasis`` safely."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        return cls(
            encoder=payload["encoder"],
            method=str(payload["method"]),
            input_dim=int(payload["input_dim"]),
            width=int(payload["width"]),
            seed=payload.get("seed"),
            metadata=dict(payload.get("metadata", {})),
        )


@dataclass
class SensitivitySketch:
    """Output-sensitivity estimate from Hutchinson VJP probes or loss gradients."""

    matrix: torch.Tensor | None
    diagonal: torch.Tensor
    num_probes: int
    seed: int | None = None
    estimator: str = "hutchinson_vjp"

    def __post_init__(self) -> None:
        if self.diagonal.ndim != 1:
            raise ValueError(f"diagonal must be 1D (d,), got shape {tuple(self.diagonal.shape)}")
        d = self.diagonal.shape[0]
        if self.matrix is not None and tuple(self.matrix.shape) != (d, d):
            raise ValueError(
                f"matrix shape {tuple(self.matrix.shape)} does not match diagonal dim {d}"
            )
        if self.num_probes <= 0:
            raise ValueError(f"num_probes must be positive, got {self.num_probes}")


@dataclass
class ConversionReport:
    """Accounting report produced by native block/group conversion."""

    method: str
    input_dim: int
    width: int
    layer_indices: list[int]
    original_bytes: int
    native_narrow_bytes: int
    adapter_bytes: int
    total_wrapped_bytes: int
    dtype: str

    @property
    def compression_ratio_native(self) -> float:
        """Ratio ``native_narrow_bytes / original_bytes``."""
        return self.native_narrow_bytes / self.original_bytes if self.original_bytes else 1.0


class ActivationProfilerProtocol(Protocol):
    """Collects residual-stream covariance matrices with bounded memory."""

    def update(self, hidden_states: torch.Tensor) -> None: ...
    def covariance(self) -> torch.Tensor: ...
    def reset(self) -> None: ...


class SensitivityEstimatorProtocol(Protocol):
    """Estimates input sensitivity ``S ≈ E[J^T J]`` without materializing ``J``."""

    def estimate_from_vjp(
        self,
        vjp_fn: Callable[[torch.Tensor], torch.Tensor],
        output_shape: tuple[int, ...],
        input_dim: int,
        num_probes: int = 8,
        seed: int = 0,
    ) -> SensitivitySketch: ...


class CoordinateSelectorProtocol(Protocol):
    """Fits orthonormal residual coordinate bases of target width ``r``."""

    def fit_basis(
        self,
        method: str,
        sigma_h: torch.Tensor,
        width: int,
        *,
        s_diag: torch.Tensor | None = None,
        s_mat: torch.Tensor | None = None,
        seed: int = 0,
        eps: float = 1e-6,
    ) -> CoordinateBasis: ...


class NativeBlockConverterProtocol(Protocol):
    """Converts ``Qwen2DecoderLayer`` modules into native narrow blocks."""

    def convert_layer(
        self,
        layer: nn.Module,
        basis: CoordinateBasis,
        *,
        dtype: torch.dtype | None = None,
    ) -> nn.Module: ...
