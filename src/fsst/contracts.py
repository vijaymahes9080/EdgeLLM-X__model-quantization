"""Typed contracts for Functional State-Space Transplantation (FSST)."""

from __future__ import annotations

from typing import Any, Protocol, Sequence, runtime_checkable

import torch


@runtime_checkable
class TeacherResponseCollector(Protocol):
    """Collects dense teacher outputs and perturbation deltas for calibration."""

    def collect_outputs(
        self,
        inputs: torch.Tensor,
        *,
        layer_idx: int,
    ) -> torch.Tensor:
        """Return teacher hidden/attention output for ``inputs`` at ``layer_idx``."""
        ...

    def collect_perturbation_delta(
        self,
        base_inputs: torch.Tensor,
        perturbed_inputs: torch.Tensor,
        *,
        layer_idx: int,
        mode: str,
    ) -> torch.Tensor:
        """Return ``F_teacher(perturbed) - F_teacher(base)`` for the given mode."""
        ...


@runtime_checkable
class StateSpaceTransplant(Protocol):
    """Recurrent replacement block with exact prefill/decode equivalence."""

    def init_state(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Any:
        """Allocate a deterministic zero-initialized recurrent state."""
        ...

    def reset(self) -> None:
        """Clear any cached internal state to prevent cross-request leakage."""
        ...

    def forward_sequence(
        self,
        x: torch.Tensor,
        state: Any | None = None,
    ) -> tuple[torch.Tensor, Any]:
        """Process a sequence ``(B, T, D)`` causally and return ``(y, new_state)``."""
        ...

    def decode_step(
        self,
        x_t: torch.Tensor,
        state: Any,
    ) -> tuple[torch.Tensor, Any]:
        """Process a single token ``(B, D)`` or ``(B, 1, D)`` incrementally."""
        ...

    def parameter_count(self) -> int:
        """Return total number of trainable/stored scalar parameters."""
        ...

    def serialized_bytes(self) -> int:
        """Return exact byte length of the serialized checkpoint payload."""
        ...

    def state_bytes(
        self,
        batch_size: int = 1,
        *,
        dtype: torch.dtype | None = None,
    ) -> int:
        """Return persistent recurrent state size in bytes."""
        ...


@runtime_checkable
class FunctionalResponseLoss(Protocol):
    """Objective combining output MSE, perturbation-delta MSE, KL, and stability."""

    def compute(
        self,
        *,
        student_out: torch.Tensor | None = None,
        teacher_out: torch.Tensor | None = None,
        student_delta_cont: torch.Tensor | None = None,
        teacher_delta_cont: torch.Tensor | None = None,
        student_delta_disc: torch.Tensor | None = None,
        teacher_delta_disc: torch.Tensor | None = None,
        student_logits: torch.Tensor | None = None,
        teacher_logits: torch.Tensor | None = None,
        transition_a: torch.Tensor | None = None,
        recurrent_state: torch.Tensor | None = None,
    ) -> Any:
        """Return a scalar loss breakdown."""
        ...


@runtime_checkable
class BlockSensitivityProfiler(Protocol):
    """Measures retrieval and output sensitivity of candidate attention layers."""

    def profile_layers(
        self,
        layer_indices: Sequence[int],
        inputs: torch.Tensor,
    ) -> dict[int, dict[str, float]]:
        """Return per-layer sensitivity metrics keyed by layer index."""
        ...


@runtime_checkable
class HybridArchitecturePlanner(Protocol):
    """Selects which attention layers to retain vs. transplant under a budget."""

    def select_retained_layers(
        self,
        sensitivity_scores: dict[int, float],
        *,
        num_retain: int,
    ) -> list[int]:
        """Return sorted indices of attention blocks to keep dense."""
        ...
