"""Unit tests for Flash-Backed / Sparse-Neuron 32B Layer Streaming."""

from pathlib import Path

import numpy as np
import pytest
import torch

from src.memory.flash_streamer import (
    FlashLayerStreamer,
    HotNeuronCache,
    benchmark_flash_streaming,
    create_flash_weight_file,
)


def test_hot_neuron_cache_hits_and_misses() -> None:
    cache = HotNeuronCache(max_bundles=4)
    bundle = lambda v: np.full((16,), v, dtype=np.int8)  # noqa: E731

    assert cache.get(0, 1) is None
    assert cache.misses == 1
    cache.put(0, 1, bundle(1))
    assert cache.get(0, 1) is not None
    assert cache.hits == 1

    # Distinct keys are tracked separately.
    assert cache.get(0, 2) is None
    assert cache.get(1, 1) is None
    assert cache.misses == 3
    assert cache.hits == 1

    # Hit rate reflects hits / (hits + misses).
    assert abs(cache.hit_rate - 0.25) < 1e-9


def test_hot_neuron_cache_lru_eviction() -> None:
    import numpy as np

    cache = HotNeuronCache(max_bundles=2)
    cache.put(0, 1, np.array([1], dtype=np.int8))
    cache.put(0, 2, np.array([2], dtype=np.int8))
    # (0,1) is now LRU; adding (0,3) evicts it.
    cache.put(0, 3, np.array([3], dtype=np.int8))
    assert cache.get(0, 1) is None
    assert cache.get(0, 2) is not None
    assert cache.get(0, 3) is not None


def test_flash_streamer_multi_token_with_cache(tmp_path: Path) -> None:
    weight_path = tmp_path / "weights.bin"
    num_layers, hidden_dim, intermediate_dim = 4, 256, 512
    create_flash_weight_file(
        weight_path,
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
    )

    x = torch.randn(hidden_dim, dtype=torch.float32)
    with FlashLayerStreamer(
        weight_path=weight_path,
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        rss_budget_mb=1200.0,
        cache_max_bundles=1024,
    ) as streamer:
        out, metrics = streamer.stream_forward_pass(
            x, sparsity=0.9, prefetch=True, num_tokens=8, temporal_locality=0.7
        )

    assert out.shape == (hidden_dim,)
    assert torch.isfinite(out).all()
    assert metrics.within_rss_budget is True
    assert metrics.num_tokens == 8
    assert metrics.cache_hits + metrics.cache_misses > 0
    assert metrics.effective_tok_s > 0.0


def test_benchmark_flash_streaming_helper(tmp_path: Path) -> None:
    metrics = benchmark_flash_streaming(
        weight_dir=tmp_path,
        num_layers=4,
        hidden_dim=256,
        intermediate_dim=512,
        sparsity=0.8,
        prefetch=True,
    )
    assert metrics.within_rss_budget is True
    assert metrics.latency_ms > 0.0
    assert metrics.effective_tok_s > 0.0
