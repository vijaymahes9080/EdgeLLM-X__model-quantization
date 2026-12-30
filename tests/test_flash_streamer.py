"""Unit tests for Flash-Backed / Sparse-Neuron 32B Layer Streaming."""

from pathlib import Path

import pytest
import torch

from src.memory.flash_streamer import (
    FlashLayerStreamer,
    benchmark_flash_streaming,
    create_flash_weight_file,
)


def test_flash_streamer_sparse_and_prefetch(tmp_path: Path) -> None:
    weight_path = tmp_path / "weights.bin"
    num_layers, hidden_dim, intermediate_dim = 4, 256, 512
    total_bytes = create_flash_weight_file(
        weight_path,
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
    )
    assert total_bytes == num_layers * hidden_dim * intermediate_dim

    x = torch.randn(hidden_dim, dtype=torch.float32)
    with FlashLayerStreamer(
        weight_path=weight_path,
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        rss_budget_mb=1200.0,
    ) as streamer:
        out, metrics = streamer.stream_forward_pass(x, sparsity=0.9, prefetch=True)

    assert out.shape == (hidden_dim,)
    assert torch.isfinite(out).all()
    assert metrics.within_rss_budget is True
    assert metrics.peak_rss_mb <= 1200.0
    assert metrics.bytes_read_mb < metrics.total_model_mb
    assert metrics.effective_tok_s > 0.0


def test_flash_streamer_edge_cases(tmp_path: Path) -> None:
    missing = tmp_path / "missing.bin"
    with pytest.raises(FileNotFoundError):
        FlashLayerStreamer(missing, num_layers=2, hidden_dim=64, intermediate_dim=128)

    weight_path = tmp_path / "small.bin"
    create_flash_weight_file(weight_path, num_layers=2, hidden_dim=64, intermediate_dim=128)
    with FlashLayerStreamer(weight_path, num_layers=2, hidden_dim=64, intermediate_dim=128) as s:
        with pytest.raises(ValueError):
            s.stream_forward_pass(torch.randn(64), sparsity=1.0)
        with pytest.raises(ValueError):
            s.stream_forward_pass(torch.randn(64), sparsity=-0.1)
        with pytest.raises(ValueError):
            s.stream_forward_pass(torch.randn(32), sparsity=0.5)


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
