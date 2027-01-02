"""Minimal contracts and ABCs/Protocols for Adaptive Latent Recurrence (ALR)."""

from __future__ import annotations

import os
import time
from typing import Any, Literal, Protocol, runtime_checkable

import psutil
import torch

KVPolicy = Literal["shared_1x", "per_iter_Tx"]
MemoryCategory = Literal["within_token_A", "cross_token_B"]


@runtime_checkable
class RecurrentCore(Protocol):
    """Single recurrent step operator R_phi."""

    def forward(
        self,
        hidden: torch.Tensor,
        state: torch.Tensor | None,
        phase: torch.Tensor | int | None,
        context: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        ...


@runtime_checkable
class StateTransition(Protocol):
    """Compact latent state transition operator G_theta."""

    def initialize(
        self,
        batch_size: int,
        device: torch.device | str,
        dtype: torch.dtype,
        seq_len: int | None = None,
    ) -> torch.Tensor:
        ...

    def update(
        self,
        hidden: torch.Tensor,
        previous_state: torch.Tensor,
        phase: torch.Tensor,
    ) -> torch.Tensor:
        ...

    def reset(self) -> None:
        ...


@runtime_checkable
class IterationController(Protocol):
    """Controls iteration stopping and enforces hard upper bound."""

    def should_continue(
        self,
        hidden: torch.Tensor,
        state: torch.Tensor | None,
        iteration: int,
    ) -> bool:
        ...

    def maximum_iterations(self) -> int:
        ...


@runtime_checkable
class TeacherTrajectoryCollector(Protocol):
    """Collects teacher intermediate hidden states across selected layers."""

    def capture(
        self,
        inputs: dict[str, torch.Tensor],
        selected_layers: list[int],
    ) -> dict[str, Any]:
        ...


@runtime_checkable
class ResourceProfiler(Protocol):
    """Measures host memory, storage I/O, and wall-clock latency."""

    def measure_system_memory(self) -> dict[str, float]:
        ...

    def measure_storage_io(self) -> dict[str, int]:
        ...

    def measure_latency(self) -> float:
        ...


class FixedIterationController:
    """Deterministic fixed-depth iteration controller with hard ceiling."""

    def __init__(self, num_iterations: int, max_iterations: int | None = None) -> None:
        if num_iterations <= 0:
            raise ValueError(f"num_iterations must be positive, got {num_iterations}")
        limit = num_iterations if max_iterations is None else max_iterations
        if limit < num_iterations:
            raise ValueError(
                f"max_iterations ({limit}) must be >= num_iterations ({num_iterations})"
            )
        self.num_iterations = int(num_iterations)
        self._max_iterations = int(limit)

    def should_continue(
        self,
        hidden: torch.Tensor,
        state: torch.Tensor | None,
        iteration: int,
    ) -> bool:
        if iteration < 0:
            raise ValueError(f"iteration must be non-negative, got {iteration}")
        if iteration >= self._max_iterations:
            return False
        return iteration < self.num_iterations

    def maximum_iterations(self) -> int:
        return self._max_iterations


class SystemResourceProfiler:
    """Lightweight host resource profiler backed by psutil and perf_counter."""

    def __init__(self) -> None:
        self._proc = psutil.Process(os.getpid())
        self._start_time = time.perf_counter()

    def reset_timer(self) -> None:
        self._start_time = time.perf_counter()

    def measure_system_memory(self) -> dict[str, float]:
        mem = self._proc.memory_info()
        vm = psutil.virtual_memory()
        return {
            "rss_mb": mem.rss / (1024.0 * 1024.0),
            "vms_mb": mem.vms / (1024.0 * 1024.0),
            "system_total_mb": vm.total / (1024.0 * 1024.0),
            "system_used_mb": vm.used / (1024.0 * 1024.0),
            "system_available_mb": vm.available / (1024.0 * 1024.0),
        }

    def measure_storage_io(self) -> dict[str, int]:
        try:
            io = self._proc.io_counters()
            return {
                "read_bytes": int(io.read_bytes),
                "write_bytes": int(io.write_bytes),
                "read_count": int(io.read_count),
                "write_count": int(io.write_count),
            }
        except (AttributeError, psutil.AccessDenied):
            return {"read_bytes": 0, "write_bytes": 0, "read_count": 0, "write_count": 0}

    def measure_latency(self) -> float:
        return float(time.perf_counter() - self._start_time)
