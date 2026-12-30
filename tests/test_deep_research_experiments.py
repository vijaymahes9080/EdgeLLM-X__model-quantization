"""Falsifiable experiment harness for Deep Research & NotebookLM upgrades."""

from __future__ import annotations

import time
import tracemalloc

import torch

from src.hardware.profiler import HARDWARE_PRESETS
from src.knowledge.fts5_store import FlashFTS5KnowledgeStore
from src.memory.kv_manager import (
    pmkvq_progressive_shrink,
    pmkvq_shrink_step,
    quantize_kv_cache,
)
from src.offline_intel.pal_engine import RestrictedPALEngine
from src.policy.feasibility import HardwareEnvelope, ModelSpec, PhysicalFeasibilityEngine


def test_flash_fts5_wal_persistence_and_low_ram_recall(tmp_path) -> None:
    db_path = tmp_path / "knowledge_fts5.db"
    corpus = [
        {
            "doc_id": f"doc_{i}",
            "title": f"Edge Optimization Note {i}",
            "content": (
                "PM-KVQ progressive KV-cache quantization shrinks 16-bit to 2-bit "
                "using integer right-shift arithmetic on 2GB edge devices."
                if i == 42
                else f"General systems note {i} about embedded storage and telemetry."
            ),
            "metadata": {"idx": i},
        }
        for i in range(500)
    ]

    with FlashFTS5KnowledgeStore(db_path) as store:
        assert store.journal_mode() == "wal"
        inserted = store.add_chunks(corpus)
        assert inserted == 500
        assert store.count() == 500

    # Re-open from flash to verify persistence and measure query RAM + latency
    tracemalloc.start()
    with FlashFTS5KnowledgeStore(db_path) as reopened:
        assert reopened.count() == 500
        t0 = time.perf_counter()
        results = reopened.search("PM-KVQ progressive quantization 2GB", top_k=3)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert len(results) >= 1
    assert results[0]["doc_id"] == "doc_42"
    assert peak_bytes < 50 * 1024 * 1024  # < 50 MB resident Python allocation
    assert elapsed_ms < 50.0  # low-millisecond flash query


def test_pmkvq_equivalent_right_shift_and_kivi_comparison() -> None:
    # Exact boundary verification of X_b = ((2^(2b) - 2^b + 1) * (X_2b + 2^(b-1))) >> 3b
    x16 = torch.tensor([0, 65535], dtype=torch.int64)
    x8 = pmkvq_shrink_step(x16, target_bits=8)
    x4 = pmkvq_shrink_step(x8, target_bits=4)
    x2 = pmkvq_shrink_step(x4, target_bits=2)
    assert x8.tolist() == [0, 255]
    assert x4.tolist() == [0, 15]
    assert x2.tolist() == [0, 3]

    torch.manual_seed(7)
    k = torch.randn(1, 4, 64, 32)
    v = torch.randn(1, 4, 64, 32)

    k_kivi4, v_kivi4 = quantize_kv_cache(k, v, bits=4)
    k_kivi2, v_kivi2 = quantize_kv_cache(k, v, bits=2)

    k_pm4 = pmkvq_progressive_shrink(k, target_bits=4, dim=-2)
    k_pm2 = pmkvq_progressive_shrink(k, target_bits=2, dim=-2)
    v_pm2 = pmkvq_progressive_shrink(v, target_bits=2, dim=-1)

    mse_kivi4 = torch.mean((k - k_kivi4) ** 2).item()
    mse_pm4 = torch.mean((k - k_pm4) ** 2).item()
    mse_kivi2 = torch.mean((k - k_kivi2) ** 2).item()
    mse_pm2 = torch.mean((k - k_pm2) ** 2).item()
    mse_v_pm2 = torch.mean((v - v_pm2) ** 2).item()

    # 4-bit must be more accurate than 2-bit
    assert mse_pm4 < mse_pm2
    assert mse_kivi4 < mse_kivi2
    # Progressive 2-bit should remain bounded and competitive with KIVI-2
    assert mse_pm2 < 0.6
    assert mse_v_pm2 < 0.6
    assert v_kivi4.shape == v.shape
    assert v_kivi2.shape == v.shape


def test_pal_deterministic_arithmetic_and_2gb_rss_budget() -> None:
    pal = RestrictedPALEngine()
    res = pal.evaluate("(1200 - 384) * 2 + 128")
    assert res.success is True
    assert res.result == 1760

    preset = HARDWARE_PRESETS["2gb-extreme-edge"]
    assert preset.total_ram_mb == 2048.0
    assert preset.usable_ram_mb <= 1248.0

    hw = HardwareEnvelope(
        device_name=preset.name,
        available_ram_mb=1200.0,
        total_ram_mb=preset.total_ram_mb,
        cpu_cores=preset.cpu_cores,
        has_gpu=preset.has_gpu,
        vram_mb=preset.vram_mb,
        memory_bandwidth_gb_s=preset.memory_bandwidth_gb_s,
    )

    engine = PhysicalFeasibilityEngine()
    # 0.5B Q4 model fits within 1200 MB RSS budget; 7B Q4 must be rejected
    small_check = engine.evaluate(
        hw,
        ModelSpec(name="edge-0.5b", param_count_b=0.5),
    )
    large_check = engine.evaluate(
        hw,
        ModelSpec(name="large-7b", param_count_b=7.0),
    )
    assert small_check.feasible is True
    assert large_check.feasible is False
