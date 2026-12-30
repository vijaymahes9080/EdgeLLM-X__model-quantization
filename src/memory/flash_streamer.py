"""Flash-Backed / Sparse-Neuron 32B Layer Streaming (LLM in a flash / PowerInfer-2 style).

Streams oversized model weights (e.g. 32B-class 4-bit/8-bit packed layers) from
disk via `mmap` under a strict <= 1,200 MB RSS budget, exploiting activation
sparsity (sp=0.5..0.9) and row-column neuron bundling + asynchronous prefetching.
"""

from __future__ import annotations

import mmap
import os
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch


def get_process_rss_mb() -> float:
    """Return current process RSS in MB."""
    try:
        import psutil  # type: ignore

        return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return pmc.WorkingSetSize / (1024.0 * 1024.0)
        except Exception:
            pass
    return 0.0


@dataclass
class FlashStreamMetrics:
    """Measured telemetry from a disk-backed mmap sparse streaming pass."""

    num_layers: int
    hidden_dim: int
    intermediate_dim: int
    sparsity: float
    prefetch: bool
    total_model_mb: float
    bytes_read_mb: float
    latency_ms: float
    effective_tok_s: float
    peak_rss_mb: float
    rss_budget_mb: float
    within_rss_budget: bool


def create_flash_weight_file(
    path: Path,
    num_layers: int = 64,
    hidden_dim: int = 5120,
    intermediate_dim: int = 13824,
    dtype: np.dtype = np.dtype(np.int8),
) -> int:
    """Materialize a disk-backed weight file with row-column bundled FFN neurons.

    Each layer stores `intermediate_dim` neuron bundles of size `hidden_dim`
    (int8 quantized). Uses sparse-friendly chunked writes so creation is fast
    and does not spike RSS.
    Returns total file size in bytes.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bytes_per_elem = dtype.itemsize
    layer_bytes = intermediate_dim * hidden_dim * bytes_per_elem
    total_bytes = num_layers * layer_bytes

    rng = np.random.default_rng(42)
    # Write a repeatable 1-layer pattern to keep disk initialization fast
    pattern = rng.integers(-64, 64, size=(intermediate_dim, hidden_dim), dtype=dtype)
    raw_layer = pattern.tobytes()

    with path.open("wb") as f:
        for _ in range(num_layers):
            f.write(raw_layer)

    return total_bytes


class FlashLayerStreamer:
    """Mmap-backed sparse-neuron layer streamer for oversized models on <= 1,200 MB RSS."""

    def __init__(
        self,
        weight_path: Path,
        num_layers: int,
        hidden_dim: int,
        intermediate_dim: int,
        rss_budget_mb: float = 1200.0,
    ) -> None:
        self.weight_path = Path(weight_path)
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.rss_budget_mb = rss_budget_mb
        self.layer_bytes = intermediate_dim * hidden_dim  # int8 = 1 byte/elem
        self.expected_bytes = self.num_layers * self.layer_bytes

        if not self.weight_path.exists():
            raise FileNotFoundError(f"Flash weight file not found: {self.weight_path}")
        actual_size = self.weight_path.stat().st_size
        if actual_size < self.expected_bytes:
            raise ValueError(
                f"Weight file too small: {actual_size} < expected {self.expected_bytes} bytes"
            )

        self._file = self.weight_path.open("rb")
        self._mmap = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        self._executor: Optional[ThreadPoolExecutor] = ThreadPoolExecutor(max_workers=1)

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        if getattr(self, "_mmap", None) is not None:
            self._mmap.close()
            self._mmap = None  # type: ignore
        if getattr(self, "_file", None) is not None:
            self._file.close()
            self._file = None  # type: ignore

    def __enter__(self) -> "FlashLayerStreamer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _read_sparse_layer_bundle(self, layer_idx: int, active_indices: np.ndarray) -> np.ndarray:
        """Read only the active row-column neuron bundles for `layer_idx` from mmap."""
        base_offset = layer_idx * self.layer_bytes
        row_bytes = self.hidden_dim
        # Allocate only for active neurons: (k, hidden_dim)
        out = np.empty((len(active_indices), self.hidden_dim), dtype=np.int8)
        mv = memoryview(self._mmap)
        for i, idx in enumerate(active_indices):
            start = base_offset + int(idx) * row_bytes
            out[i] = np.frombuffer(mv[start : start + row_bytes], dtype=np.int8)
        return out

    def stream_forward_pass(
        self,
        hidden_state: torch.Tensor,
        sparsity: float = 0.9,
        prefetch: bool = True,
    ) -> tuple[torch.Tensor, FlashStreamMetrics]:
        """Execute a 1-token forward pass across all layers with sparse neuron streaming."""
        if not (0.0 <= sparsity < 1.0):
            raise ValueError(f"sparsity must be in [0.0, 1.0), got {sparsity}")

        k_active = max(1, int(round(self.intermediate_dim * (1.0 - sparsity))))
        rng = np.random.default_rng(123)

        # Pre-compute active neuron indices per layer (simulating router / predictor)
        layer_indices = [
            np.sort(rng.choice(self.intermediate_dim, size=k_active, replace=False))
            for _ in range(self.num_layers)
        ]

        x_np = hidden_state.detach().cpu().numpy().astype(np.float32).reshape(-1)
        if x_np.shape[0] != self.hidden_dim:
            raise ValueError(f"hidden_state dim {x_np.shape[0]} != {self.hidden_dim}")

        peak_rss = get_process_rss_mb()
        bytes_read = 0
        t0 = time.perf_counter()

        next_future: Optional[Future[np.ndarray]] = None
        if prefetch and self._executor is not None and self.num_layers > 0:
            next_future = self._executor.submit(
                self._read_sparse_layer_bundle, 0, layer_indices[0]
            )

        for layer_idx in range(self.num_layers):
            if next_future is not None:
                weights_int8 = next_future.result()
                if layer_idx + 1 < self.num_layers and self._executor is not None:
                    next_future = self._executor.submit(
                        self._read_sparse_layer_bundle,
                        layer_idx + 1,
                        layer_indices[layer_idx + 1],
                    )
                else:
                    next_future = None
            else:
                weights_int8 = self._read_sparse_layer_bundle(layer_idx, layer_indices[layer_idx])

            bytes_read += weights_int8.nbytes
            # Real sparse matvec: (k_active, hidden_dim) @ (hidden_dim,)
            act = weights_int8.astype(np.float32) @ x_np
            # Simple non-linear residual update keeping norm bounded
            scale = 1.0 / (np.linalg.norm(act) + 1e-6)
            x_np = x_np + (act[: self.hidden_dim] * scale if len(act) >= self.hidden_dim else np.pad(act, (0, self.hidden_dim - len(act))) * scale)

            cur_rss = get_process_rss_mb()
            if cur_rss > peak_rss:
                peak_rss = cur_rss

        latency_ms = (time.perf_counter() - t0) * 1000.0
        tok_s = 1000.0 / latency_ms if latency_ms > 0 else 0.0

        metrics = FlashStreamMetrics(
            num_layers=self.num_layers,
            hidden_dim=self.hidden_dim,
            intermediate_dim=self.intermediate_dim,
            sparsity=sparsity,
            prefetch=prefetch,
            total_model_mb=self.expected_bytes / (1024.0 * 1024.0),
            bytes_read_mb=bytes_read / (1024.0 * 1024.0),
            latency_ms=latency_ms,
            effective_tok_s=tok_s,
            peak_rss_mb=peak_rss,
            rss_budget_mb=self.rss_budget_mb,
            within_rss_budget=peak_rss <= self.rss_budget_mb,
        )
        return torch.from_numpy(x_np), metrics


def benchmark_flash_streaming(
    weight_dir: Path,
    num_layers: int = 16,
    hidden_dim: int = 2048,
    intermediate_dim: int = 5632,
    sparsity: float = 0.9,
    prefetch: bool = True,
    rss_budget_mb: float = 1200.0,
) -> FlashStreamMetrics:
    """Create a disk-backed weight file, stream it via mmap, and return measured metrics."""
    weight_path = Path(weight_dir) / "flash_32b_stream.bin"
    create_flash_weight_file(
        weight_path,
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
    )
    hidden = torch.randn(hidden_dim, dtype=torch.float32)
    with FlashLayerStreamer(
        weight_path=weight_path,
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        rss_budget_mb=rss_budget_mb,
    ) as streamer:
        _, metrics = streamer.stream_forward_pass(
            hidden_state=hidden,
            sparsity=sparsity,
            prefetch=prefetch,
        )
    return metrics
