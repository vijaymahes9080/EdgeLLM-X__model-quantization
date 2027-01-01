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


class HotNeuronCache:
    """LRU cache of recently activated neuron bundles (PowerInfer-2 style hot-neuron caching).

    Keeps activated row-column bundles in RAM so that subsequent tokens
    that activate the same neurons avoid re-reading from mmap/disk.
    Bounded by ``max_bundles`` to respect the RSS budget.
    """

    def __init__(self, max_bundles: int = 1024) -> None:
        self.max_bundles = max(1, max_bundles)
        self._cache: dict[tuple[int, int], np.ndarray] = {}
        self._order: list[tuple[int, int]] = []
        self.hits = 0
        self.misses = 0

    def get(self, layer_idx: int, neuron_idx: int) -> np.ndarray | None:
        key = (layer_idx, neuron_idx)
        if key in self._cache:
            self._order.remove(key)
            self._order.append(key)
            self.hits += 1
            return self._cache[key]
        self.misses += 1
        return None

    def put(self, layer_idx: int, neuron_idx: int, bundle: np.ndarray) -> None:
        key = (layer_idx, neuron_idx)
        if key in self._cache:
            self._order.remove(key)
        elif len(self._cache) >= self.max_bundles:
            lru_key = self._order.pop(0)
            del self._cache[lru_key]
        self._cache[key] = bundle.copy()
        self._order.append(key)

    def __len__(self) -> int:
        return len(self._cache)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0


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
    num_tokens: int = 1
    cache_hits: int = 0
    cache_misses: int = 0
    cache_hit_rate: float = 0.0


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
        cache_max_bundles: int = 1024,
    ) -> None:
        self.weight_path = Path(weight_path)
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.rss_budget_mb = rss_budget_mb
        self.layer_bytes = intermediate_dim * hidden_dim  # int8 = 1 byte/elem
        self.expected_bytes = self.num_layers * self.layer_bytes
        self.cache = HotNeuronCache(max_bundles=cache_max_bundles)
        self._bytes_read = 0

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

    def _read_sparse_layer_bundle_cached(
        self, layer_idx: int, active_indices: np.ndarray
    ) -> np.ndarray:
        """Read active neuron bundles, serving from hot-neuron cache when possible.

        Cache hits avoid any mmap/disk read. Cache misses read from mmap and
        populate the cache. Bytes are only counted for cache misses.
        """
        bundles: list[np.ndarray] = []
        for idx in active_indices:
            cached = self.cache.get(layer_idx, int(idx))
            if cached is not None:
                bundles.append(cached)
                continue
            row_bytes = self.hidden_dim
            base_offset = layer_idx * self.layer_bytes
            start = base_offset + int(idx) * row_bytes
            bundle = np.frombuffer(
                memoryview(self._mmap)[start : start + row_bytes], dtype=np.int8
            ).copy()
            self.cache.put(layer_idx, int(idx), bundle)
            self._bytes_read += bundle.nbytes
            bundles.append(bundle)
        if not bundles:
            return np.empty((0, self.hidden_dim), dtype=np.int8)
        return np.stack(bundles, axis=0)

    def stream_forward_pass(
        self,
        hidden_state: torch.Tensor,
        sparsity: float = 0.9,
        prefetch: bool = True,
        num_tokens: int = 1,
        temporal_locality: float = 0.7,
    ) -> tuple[torch.Tensor, FlashStreamMetrics]:
        """Execute a multi-token forward pass across all layers with sparse neuron streaming.

        Each token activates a subset of FFN neurons. Consecutive tokens reuse a
        fraction (``temporal_locality``) of the previous token's active neurons,
        modeling real-world temporal locality. Activated bundles are served from
        the hot-neuron cache when available, avoiding re-reads from mmap/disk.

        Args:
            hidden_state: Input activation of shape ``(hidden_dim,)``.
            sparsity: Fraction of neurons skipped (0.0 = dense, 0.9 = 90% sparse).
            prefetch: Whether to asynchronously prefetch the next layer's bundles.
            num_tokens: Number of tokens to simulate in this pass.
            temporal_locality: Fraction of active neurons reused from the previous
                token (0.0 = fully independent, 1.0 = identical set).

        Returns:
            Final hidden state and measured metrics.
        """
        if not (0.0 <= sparsity < 1.0):
            raise ValueError(f"sparsity must be in [0.0, 1.0), got {sparsity}")
        if not (0.0 <= temporal_locality <= 1.0):
            raise ValueError(f"temporal_locality must be in [0.0, 1.0], got {temporal_locality}")
        if num_tokens < 1:
            raise ValueError(f"num_tokens must be >= 1, got {num_tokens}")

        k_active = max(1, int(round(self.intermediate_dim * (1.0 - sparsity))))
        rng = np.random.default_rng(123)

        # Pre-compute active neuron indices per layer for the first token.
        prev_indices: list[np.ndarray] = [
            np.sort(rng.choice(self.intermediate_dim, size=k_active, replace=False))
            for _ in range(self.num_layers)
        ]

        x_np = hidden_state.detach().cpu().numpy().astype(np.float32).reshape(-1)
        if x_np.shape[0] != self.hidden_dim:
            raise ValueError(f"hidden_state dim {x_np.shape[0]} != {self.hidden_dim}")

        peak_rss = get_process_rss_mb()
        bytes_read = 0
        self.cache.hits = 0
        self.cache.misses = 0
        t0 = time.perf_counter()

        for token_idx in range(num_tokens):
            if token_idx > 0:
                # Temporal locality: reuse a fraction of previous token's indices,
                # resample the rest to simulate a shifting router distribution.
                layer_indices: list[np.ndarray] = []
                for layer_idx in range(self.num_layers):
                    prev = prev_indices[layer_idx]
                    keep = max(1, int(round(k_active * temporal_locality)))
                    keep_idx = prev[:keep]
                    new_count = k_active - keep
                    if new_count > 0:
                        new_idx = np.sort(
                            rng.choice(
                                self.intermediate_dim,
                                size=new_count,
                                replace=False,
                            )
                        )
                        combined = np.sort(np.concatenate([keep_idx, new_idx]))
                    else:
                        combined = keep_idx
                    layer_indices.append(combined)
                prev_indices = layer_indices
            else:
                layer_indices = prev_indices

            next_future = None
            if prefetch and self._executor is not None and self.num_layers > 0:
                next_future = self._executor.submit(
                    self._read_sparse_layer_bundle_cached,
                    0,
                    layer_indices[0],
                )

            for layer_idx in range(self.num_layers):
                if next_future is not None:
                    weights_int8 = next_future.result()
                    if layer_idx + 1 < self.num_layers and self._executor is not None:
                        next_future = self._executor.submit(
                            self._read_sparse_layer_bundle_cached,
                            layer_idx + 1,
                            layer_indices[layer_idx + 1],
                        )
                    else:
                        next_future = None
                else:
                    weights_int8 = self._read_sparse_layer_bundle_cached(
                        layer_idx, layer_indices[layer_idx]
                    )

                # bytes_read is tracked inside _read_sparse_layer_bundle_cached
                # via the shared counter; we count cache misses here instead.
                act = weights_int8.astype(np.float32) @ x_np
                scale = 1.0 / (np.linalg.norm(act) + 1e-6)
                x_np = x_np + (
                    act[: self.hidden_dim] * scale
                    if len(act) >= self.hidden_dim
                    else np.pad(act, (0, self.hidden_dim - len(act))) * scale
                )

                cur_rss = get_process_rss_mb()
                if cur_rss > peak_rss:
                    peak_rss = cur_rss

        latency_ms = (time.perf_counter() - t0) * 1000.0
        # Tokens per second across the entire multi-token pass.
        tok_s = (num_tokens * 1000.0 / latency_ms) if latency_ms > 0 else 0.0

        total_cache = self.cache.hits + self.cache.misses
        hit_rate = self.cache.hits / total_cache if total_cache > 0 else 0.0

        metrics = FlashStreamMetrics(
            num_layers=self.num_layers,
            hidden_dim=self.hidden_dim,
            intermediate_dim=self.intermediate_dim,
            sparsity=sparsity,
            prefetch=prefetch,
            total_model_mb=self.expected_bytes / (1024.0 * 1024.0),
            bytes_read_mb=self._bytes_read / (1024.0 * 1024.0),
            latency_ms=latency_ms,
            effective_tok_s=tok_s,
            peak_rss_mb=peak_rss,
            rss_budget_mb=self.rss_budget_mb,
            within_rss_budget=peak_rss <= self.rss_budget_mb,
            num_tokens=num_tokens,
            cache_hits=self.cache.hits,
            cache_misses=self.cache.misses,
            cache_hit_rate=hit_rate,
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
    cache_max_bundles: int = 1024,
    num_tokens: int = 1,
    temporal_locality: float = 0.7,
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
        cache_max_bundles=cache_max_bundles,
    ) as streamer:
        _, metrics = streamer.stream_forward_pass(
            hidden_state=hidden,
            sparsity=sparsity,
            prefetch=prefetch,
            num_tokens=num_tokens,
            temporal_locality=temporal_locality,
        )
    return metrics
