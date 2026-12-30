from fastapi.testclient import TestClient

from src.hardware.profiler import (
    HARDWARE_PRESETS,
    get_2gb_extreme_edge_recommendation,
    get_hardware_presets,
)
from src.policy.feasibility import HardwareEnvelope, ModelSpec, PhysicalFeasibilityEngine
from src.policy.mode_engine import PolicyMode
from src.studio.api import app


def test_2gb_extreme_edge_preset_and_recommendation():
    presets = get_hardware_presets()
    assert any(p["id"] == "2gb-extreme-edge" for p in presets)

    preset = HARDWARE_PRESETS["2gb-extreme-edge"]
    assert preset.name == "2 GB Extreme-Edge Laptop"
    assert preset.total_ram_mb == 2048.0
    assert preset.os_reservation_mb == 800.0
    assert preset.usable_ram_mb == 1248.0
    assert preset.recommended_mode == "MODE_H"

    rec = get_2gb_extreme_edge_recommendation()
    assert rec["mode"] == "MODE_H"
    assert "SmolLM2-360M-Instruct" in rec["recommended_models"]
    assert "Qwen2.5-0.5B-Instruct" in rec["recommended_models"]
    assert "Qwen3-0.6B" in rec["recommended_models"]
    assert "SmolLM2-135M-Instruct" in rec["recommended_models"]
    assert "KIVI" in rec["kv_cache"]["method"]
    assert "StreamingLLM" in rec["kv_cache"]["attention_sinks"]
    assert "PAL" in rec["math_engine"]
    assert "BM25" in rec["knowledge_engine"]


def test_2gb_feasibility_rejects_large_models_and_accepts_edge_models():
    preset = HARDWARE_PRESETS["2gb-extreme-edge"]
    hw = HardwareEnvelope(
        device_name=preset.name,
        available_ram_mb=preset.usable_ram_mb,
        total_ram_mb=preset.total_ram_mb,
        cpu_cores=preset.cpu_cores,
        has_gpu=preset.has_gpu,
        vram_mb=preset.vram_mb,
        memory_bandwidth_gb_s=preset.memory_bandwidth_gb_s,
    )
    engine = PhysicalFeasibilityEngine()

    # 32B and 7B models must be rejected as MEMORY_BUDGET_EXCEEDED
    for name, params in [("Qwen2.5-32B-Instruct", 32.5), ("Qwen2.5-7B-Instruct", 7.6)]:
        res = engine.evaluate(hw, ModelSpec(name=name, param_count_b=params), mode=PolicyMode.MODE_H)
        assert res.feasible is False
        assert any("MEMORY_BUDGET_EXCEEDED" in r for r in res.blocking_reasons)

    # 0.36B - 0.6B models must be FEASIBLE on 2 GB Extreme-Edge (1248 MB usable)
    for name, params, layers, kv_heads, head_dim in [
        ("SmolLM2-360M-Instruct", 0.362, 32, 5, 64),
        ("Qwen2.5-0.5B-Instruct", 0.49, 24, 2, 64),
        ("Qwen3-0.6B", 0.60, 28, 8, 128),
    ]:
        res = engine.evaluate(
            hw,
            ModelSpec(
                name=name,
                param_count_b=params,
                num_layers=layers,
                kv_heads=kv_heads,
                head_dim=head_dim,
            ),
            mode=PolicyMode.MODE_H,
        )
        assert res.feasible is True
        assert res.blocking_reasons == []


def test_studio_api_2gb_extreme_edge_endpoints():
    client = TestClient(app)

    res_presets = client.get("/api/v1/hardware/presets")
    assert res_presets.status_code == 200
    presets = res_presets.json()
    assert any(p["id"] == "2gb-extreme-edge" and p["usable_ram_mb"] == 1248.0 for p in presets)

    res_rec = client.get("/api/v1/presets/2gb-extreme-edge")
    assert res_rec.status_code == 200
    rec = res_rec.json()
    assert rec["mode"] == "MODE_H"
    assert "Qwen2.5-0.5B-Instruct" in rec["recommended_models"]

    # Reject 7B on 2 GB usable budget
    res_7b = client.post(
        "/api/v1/feasibility/evaluate",
        json={
            "model_name": "Qwen2.5-7B-Instruct",
            "param_count_b": 7.6,
            "mode": "MODE_H",
            "available_ram_mb": 1248.0,
        },
    )
    assert res_7b.status_code == 200
    data_7b = res_7b.json()
    assert data_7b["feasible"] is False
    assert any("MEMORY_BUDGET_EXCEEDED" in r for r in data_7b["blocking_reasons"])

    # Accept 0.49B on 2 GB usable budget
    res_05b = client.post(
        "/api/v1/feasibility/evaluate",
        json={
            "model_name": "Qwen2.5-0.5B-Instruct",
            "param_count_b": 0.49,
            "mode": "MODE_H",
            "available_ram_mb": 1248.0,
        },
    )
    assert res_05b.status_code == 200
    data_05b = res_05b.json()
    assert data_05b["feasible"] is True
