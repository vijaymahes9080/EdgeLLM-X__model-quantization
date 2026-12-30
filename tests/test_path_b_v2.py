"""Tests for Path B v2 (2 GB Extreme-Edge Profile MODE_H redesign)."""

from pathlib import Path
import pytest
import torch

from src.knowledge.fts5_store import FlashFTS5KnowledgeStore
from src.memory.kv_manager import compute_kv_cache_bits, quantize_kv_k4v2, quantize_kv_unified_gdn
from src.policy.feasibility import HardwareEnvelope, ModelSpec, PhysicalFeasibilityEngine
from src.policy.mode_engine import PolicyMode
from src.reasoning.preserver import pal_eval_with_self_repair


def test_quantize_kv_k4v2_and_residual_window():
    torch.manual_seed(0)
    k = torch.randn(1, 4, 256, 128)
    v = torch.randn(1, 4, 256, 128)
    k_q, v_q = quantize_kv_k4v2(k, v, k_bits=4, v_bits=2, group_size=64, residual_length=128)

    assert k_q.shape == k.shape
    assert v_q.shape == v.shape
    # Residual window (last 128 tokens) is preserved at FP16 precision
    torch.testing.assert_close(k_q[..., -128:, :], k[..., -128:, :].half().float(), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(v_q[..., -128:, :], v[..., -128:, :].half().float(), atol=1e-3, rtol=1e-3)

    # Short sequence <= residual_length stays in FP16
    k_short = torch.randn(1, 4, 64, 128)
    v_short = torch.randn(1, 4, 64, 128)
    ks_q, vs_q = quantize_kv_k4v2(k_short, v_short, residual_length=128)
    torch.testing.assert_close(ks_q, k_short.half().float(), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(vs_q, v_short.half().float(), atol=1e-3, rtol=1e-3)

    with pytest.raises(ValueError):
        quantize_kv_k4v2(k, v, k_bits=0)


def test_compute_kv_cache_bits_exact_k4v2():
    # layers=28, kv_heads=4, head_dim=128, ctx_len=1024, R=128, G=64
    bits = compute_kv_cache_bits(
        layers=28,
        kv_heads=4,
        head_dim=128,
        ctx_len=1024,
        k_bits=4,
        v_bits=2,
        group_size=64,
        residual_length=128,
        batch_size=1,
    )
    elems_per_tok = 28 * 4 * 128
    # k_eff = 4.5, v_eff = 2.5 -> 7.0 bits/tok-elem; residual = 32.0 bits/tok-elem
    expected = elems_per_tok * ((1024 - 128) * 7.0 + 128 * 32.0)
    assert bits == pytest.approx(expected)

    # ctx_len <= residual_length -> all FP16 (16 + 16 = 32 bits/tok-elem)
    short_bits = compute_kv_cache_bits(28, 4, 128, ctx_len=64, residual_length=128)
    assert short_bits == pytest.approx(elems_per_tok * 64 * 32.0)


def test_feasibility_k4v2_and_dynamic_max_safe_ctx():
    engine = PhysicalFeasibilityEngine()
    hw_2gb = HardwareEnvelope(
        device_name="2GB-Extreme-Edge",
        available_ram_mb=2048.0,
        total_ram_mb=2048.0,
        cpu_cores=4,
    )
    model_1_5b = ModelSpec(
        name="Qwen2.5-1.5B",
        param_count_b=1.5,
        context_length=2048,
        num_layers=28,
        kv_heads=2,
        head_dim=128,
    )
    res = engine.evaluate(hw_2gb, model_1_5b, mode=PolicyMode.MODE_H, kv_scheme="K4V2")
    assert res.max_safe_ctx > 0
    # Verify K4V2 (3.50 eff bits/elem) gives larger max_safe_ctx than 4-bit KV
    ctx_4bit = engine.compute_max_safe_ctx(hw_2gb, model_1_5b, mode=PolicyMode.MODE_H, kv_bits=4.0, kv_scheme=None)
    assert res.max_safe_ctx > ctx_4bit


def test_pal_eval_with_self_repair():
    ok_res = pal_eval_with_self_repair("2 + 3 * 4")
    assert ok_res["ok"] is True
    assert ok_res["result"] == 14.0
    assert ok_res["repaired"] is False

    # SyntaxError without repair_fn
    err_res = pal_eval_with_self_repair("2 + * 4")
    assert err_res["ok"] is False
    assert "\n" not in err_res["residual_trace"]
    assert "[PAL-ERR] SyntaxError:" in err_res["residual_trace"]

    # ZeroDivisionError with bounded 1-shot repair
    repaired = pal_eval_with_self_repair("10 / 0", repair_fn=lambda expr, trace: "10 / 2")
    assert repaired["ok"] is True
    assert repaired["repaired"] is True
    assert repaired["result"] == 5.0
    assert "[PAL-ERR] ZeroDivisionError:" in repaired["residual_trace"]

    # Failing repair_fn that raises an exception
    def _bad_repair(expr: str, trace: str) -> str:
        raise RuntimeError("repair failed")

    bad_res = pal_eval_with_self_repair("10 / 0", repair_fn=_bad_repair)
    assert bad_res["ok"] is False
    assert bad_res["repaired"] is True
    assert "RuntimeError: repair failed" in bad_res["error"]


def test_offline_hybrid_rag_rrf(tmp_path: Path):
    db_path = tmp_path / "hybrid_rag.db"
    with FlashFTS5KnowledgeStore(db_path) as store:
        store.add_chunks(
            [
                {"doc_id": "d1", "title": "K4V2 Cache", "content": "Asymmetric K4V2 KV cache quantization with R=128."},
                {"doc_id": "d2", "title": "MODE_H", "content": "2 GB extreme edge profile uses 2048 MB budget for KV cache."},
                {"doc_id": "d3", "title": "PAL", "content": "Deterministic arithmetic offloading with 1-shot repair."},
                {"doc_id": "d4", "title": "Cooking", "content": "Boil water and add pasta for ten minutes."},
            ]
        )
        hits = store.hybrid_search_rrf("K4V2 cache quantization", top_k=2)
        assert len(hits) == 2
        assert hits[0]["doc_id"] == "d1"
        assert "rrf_score" in hits[0]
        assert hits[0]["rrf_score"] > 0.0
        assert store.hybrid_search_rrf("", top_k=2) == []


def test_quantize_kv_unified_gdn():
    torch.manual_seed(0)
    k = torch.randn(1, 4, 256, 128)
    v = torch.randn(1, 4, 256, 128)
    k_q, v_q = quantize_kv_unified_gdn(k, v, gdn_ratio=0.75, k_bits=4, v_bits=2, group_size=64, residual_length=128)

    assert k_q.shape == k.shape
    assert v_q.shape == v.shape
    # Residual window (last 128 tokens) is preserved at FP16 precision
    torch.testing.assert_close(k_q[..., -128:, :], k[..., -128:, :].half().float(), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(v_q[..., -128:, :], v[..., -128:, :].half().float(), atol=1e-3, rtol=1e-3)

    # Short sequence <= residual_length stays in FP16
    k_short = torch.randn(1, 4, 64, 128)
    v_short = torch.randn(1, 4, 64, 128)
    ks_q, vs_q = quantize_kv_unified_gdn(k_short, v_short, residual_length=128)
    torch.testing.assert_close(ks_q, k_short.half().float(), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(vs_q, v_short.half().float(), atol=1e-3, rtol=1e-3)

    with pytest.raises(ValueError):
        quantize_kv_unified_gdn(k, v, gdn_ratio=1.0)
    with pytest.raises(ValueError):
        quantize_kv_unified_gdn(k, v, k_bits=3)
