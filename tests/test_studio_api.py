import tempfile
from pathlib import Path
from fastapi.testclient import TestClient
from src.studio.api import app, STATIC_DIR

client = TestClient(app)


def test_studio_health_and_static_no_cdn():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["offline_only"] is True

    index_res = client.get("/")
    assert index_res.status_code == 200
    html = index_res.text
    assert "EDGE-LLM-X" in html
    assert "https://" not in html
    assert "http://" not in html


def test_studio_api_v1_endpoints():
    hw = client.get("/api/v1/hardware/profile")
    assert hw.status_code == 200
    assert hw.json()["logical_cores"] >= 1

    policies = client.get("/api/v1/policies")
    assert policies.status_code == 200
    assert len(policies.json()) == 8

    feas = client.post("/api/v1/feasibility/evaluate", json={
        "model_name": "Qwen2.5-1.5B-Instruct",
        "param_count_b": 1.5,
        "mode": "MODE_D",
        "available_ram_mb": 4096.0,
    })
    assert feas.status_code == 200
    assert feas.json()["feasible"] is True

    gate = client.post("/api/v1/quality-gate/evaluate", json={
        "mode": "MODE_B",
        "reasoning_retention_pct": 98.5,
        "perplexity_delta_pct": 1.0,
        "is_feasible": True,
    })
    assert gate.status_code == 200
    assert gate.json()["gate_action"] == "PASS"

    pareto = client.post("/api/v1/pareto/frontier", json={
        "points": [
            {"name": "A", "memory_mb": 1000, "latency_ms": 20, "error_metric": 0.001, "energy_mj": 50},
            {"name": "B", "memory_mb": 1500, "latency_ms": 30, "error_metric": 0.005, "energy_mj": 80},
        ]
    })
    assert pareto.status_code == 200
    assert pareto.json()["frontier_count"] == 1

    offline = client.post("/api/v1/offline/query", json={"query": "sqrt(16) + 6"})
    assert offline.status_code == 200
    assert offline.json()["pal_result"] == 10.0

    with tempfile.TemporaryDirectory() as tmpdir:
        pkg = client.post("/api/v1/package/export", json={
            "model_name": "Qwen2.5-1.5B-Instruct",
            "mode": "MODE_D",
            "target_runtime": "llama.cpp",
            "output_dir": tmpdir,
        })
        assert pkg.status_code == 200
        assert len(pkg.json()["files_generated"]) == 2
        assert (Path(tmpdir) / "edgellmx_config.json").exists()
