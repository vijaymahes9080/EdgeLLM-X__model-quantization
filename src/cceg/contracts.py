"""Minimal typed contracts (protocols) for the CCEG Gate 0 probe."""

from __future__ import annotations

from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

import torch


@runtime_checkable
class ExpertGraphProtocol(Protocol):
    """Protocol representing a compiled expert execution graph."""

    graph_id: str
    mode: str
    active_fraction: float
    resident_bytes: int
    diagnostic_only: bool

    def validate(self) -> tuple[bool, list[str]]:
        """Validate graph structural invariants and dependencies."""
        ...

    def active_channels(self, layer_idx: int) -> tuple[int, ...]:
        """Return sorted unique active intermediate channel indices for a layer."""
        ...

    def to_dict(self) -> dict[str, Any]:
        """Serialize graph metadata and structure to a JSON-safe dict."""
        ...

    def signature(self) -> str:
        """Return a deterministic content hash for reproducibility checks."""
        ...


@runtime_checkable
class ExpertPartitionerProtocol(Protocol):
    """Protocol for partitioning a dense SwiGLU FFN into disjoint experts."""

    def partition(
        self,
        layer_idx: int,
        gate_weight: torch.Tensor,
        up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        num_experts: int,
        *,
        strategy: str = "weight_norm",
        activation_scores: torch.Tensor | None = None,
        seed: int = 0,
    ) -> Any:
        """Partition intermediate FFN channels into disjoint expert groups."""
        ...


@runtime_checkable
class ExpertDemandProfilerProtocol(Protocol):
    """Protocol for profiling per-channel SwiGLU activation demand."""

    def score_channels(
        self,
        x: torch.Tensor,
        gate_weight: torch.Tensor,
        up_weight: torch.Tensor,
        down_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Return non-negative per-channel contribution scores of shape [I]."""
        ...


@runtime_checkable
class BudgetControllerProtocol(Protocol):
    """Protocol for memory/expert admission control and resource accounting."""

    max_resident_bytes: int

    def admit(self, graph: ExpertGraphProtocol) -> tuple[bool, str]:
        """Check whether a graph fits within the configured budget."""
        ...

    def enforce(self, graph: ExpertGraphProtocol) -> None:
        """Raise BudgetViolationError if a graph violates budget limits."""
        ...

    def report(self) -> dict[str, Any]:
        """Return current and peak resource usage counters."""
        ...


@runtime_checkable
class ContextGraphCompilerProtocol(Protocol):
    """Protocol for compiling context-conditioned or baseline expert graphs."""

    def compile_static(
        self,
        *,
        mode: str,
        active_fraction: float,
        layer_scores: Mapping[int, torch.Tensor] | None = None,
        seed: int = 0,
        graph_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ExpertGraphProtocol:
        """Compile a static expert graph across layers."""
        ...


@runtime_checkable
class GraphExecutorProtocol(Protocol):
    """Protocol for executing masked SwiGLU sub-FFNs under a compiled graph."""

    def execute_layer(
        self,
        layer_idx: int,
        x: torch.Tensor,
        gate_weight: torch.Tensor,
        up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        graph: ExpertGraphProtocol,
        *,
        request_id: str = "default",
    ) -> torch.Tensor:
        """Execute one layer's SwiGLU FFN restricted to the graph's active experts."""
        ...

    def reset_request(self, request_id: str | None = None) -> None:
        """Clear executor state for one request or all requests."""
        ...

    def transition(
        self,
        request_id: str,
        next_graph: ExpertGraphProtocol,
        *,
        layer_sequence: Sequence[int] | None = None,
    ) -> int:
        """Transition a request to a new graph and return count of changed expert slots."""
        ...
