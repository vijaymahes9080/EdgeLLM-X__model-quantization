"""Tests for EDGE-LLM-X Stage 03 core modules."""
import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.hardware.profiler import probe_hardware
from src.profiling.sensitivity import compute_tensor_sensitivity
from src.quantization.adaptive_precision import allocate_mixed_precision, apply_simulated_quantization
from src.compression.svd_compressor import svd_compress_linear
from src.reasoning.preserver import safe_eval_arithmetic, compress_cot_tokens
from src.memory.kv_manager import quantize_kv_cache, apply_attention_sinks
from src.optimization.pareto import pareto_frontier


def test_hardware_profiler():
    prof = probe_hardware(".")
    assert prof.logical_cores >= 1
    assert prof.disk_free_gb > 0


def test_sensitivity_and_adaptive_precision():
    model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 32))
    sens = compute_tensor_sensitivity(model)
    assert len(sens) == 2
    alloc = allocate_mixed_precision(sens, high_prec_fraction=0.5, low_bits=4, high_bits=8)
    assert set(alloc.values()) == {4, 8}
    mse = apply_simulated_quantization(model, alloc)
    assert mse >= 0.0


def test_svd_compression():
    layer = nn.Linear(64, 64)
    comp = svd_compress_linear(layer, rank_ratio=0.5)
    x = torch.randn(2, 64)
    assert comp(x).shape == (2, 64)


def test_reasoning_and_memory():
    assert safe_eval_arithmetic("(12 + 8) * 3 / 2") == 30.0
    assert len(compress_cot_tokens(["a", "b", "c", "d", "e"], 0.6)) <= 3
    k = torch.randn(1, 4, 100, 32)
    v = torch.randn(1, 4, 100, 32)
    kq, vq = quantize_kv_cache(k, v, bits=2)
    assert kq.shape == k.shape and vq.shape == v.shape
    sunk = apply_attention_sinks(k, sink_tokens=4, window_size=16)
    assert sunk.shape[-2] == 20


def test_pareto_frontier():
    pts = [
        {"name": "A", "err": 0.1, "lat": 10},
        {"name": "B", "err": 0.2, "lat": 12},  # dominated by A
        {"name": "C", "err": 0.05, "lat": 20},
    ]
    pf = pareto_frontier(pts, ["err", "lat"])
    names = {p["name"] for p in pf}
    assert names == {"A", "C"}
